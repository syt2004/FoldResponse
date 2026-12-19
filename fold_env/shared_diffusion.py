"""Official Diffusion Policy U-Net with structured state conditioning.

Only the state encoder and dataset/control adapters are project-specific.
Diffusion training predicts noise or clean commands; no reward or teacher action is used
at inference. Absolute or incremental goal-frame commands use the 76-D interface.
"""
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from diffusers import DDPMScheduler, DDIMScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/diffusion_policy'))
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

from fold_env.bcrnn import command_velocity, transform_commands
from fold_env.diffusion_data import canonical_observation


class SharedDiffusion(nn.Module):
    def __init__(self, config, shapes):
        super().__init__()
        self.config, self.shapes = dict(config), dict(shapes)
        # Public labels and predictions remain absolute commands. Internally the
        # diffusion process can predict each waypoint relative to the CURRENT
        # wrist, without integrating successive deltas or changing finger labels.
        self.wrist_anchor_residual = bool(config.get('wrist_anchor_residual', False))
        if self.wrist_anchor_residual:
            if shapes.get('control_targets') != 76 or config.get('action_representation', 'absolute') != 'absolute':
                raise ValueError('Wrist anchoring requires absolute dual-hand command observations')
            self.anchor_control_offset = sum(n for k, n in sorted(shapes.items()) if k < 'control_targets')
            for name, size in [('anchor_obs_mean',76), ('anchor_obs_std',76),
                               ('anchor_action_mean',76), ('anchor_action_scale',76), ('anchor_active',76)]:
                self.register_buffer(name, torch.zeros(size), persistent=False)
            self.anchor_stats_ready = False
        self.conditioning_dropout_probability=float(config.get('conditioning_dropout_probability',0.))
        if not 0<=self.conditioning_dropout_probability<1:
            raise ValueError('Conditioning dropout probability must lie within[0,1)')
        self.joint_velocity_observation=config.get('joint_velocity_observation')
        if self.joint_velocity_observation not in (None,'captured_zero'):
            raise ValueError('Unknown joint-velocity observation mode')
        if self.joint_velocity_observation:
            if shapes.get('hands')!=824 or shapes.get('grasp_assist')!=4:
                raise ValueError('Captured velocity masking requires dual Sharpa observations')
            offsets={};offset=0
            for key,size in sorted(shapes.items()):offsets[key]=offset;offset+=size
            self.capture_offset=offsets['grasp_assist']
            self.register_buffer('capture_mean',torch.zeros(4),persistent=False)
            self.register_buffer('capture_std',torch.ones(4),persistent=False)
            self.register_buffer('joint_velocity_zero',torch.zeros(44),persistent=False)
            self.velocity_stats_ready=False
        release=config.get('adaptive_release_execution')
        if release and release.get('continuation_guard') is not None:
            from fold_env.held_chunk_execution import RELEASE_CONTINUATION_V1
            if release['continuation_guard'] != RELEASE_CONTINUATION_V1:
                raise ValueError('Unknown release continuation contract')
        if release and (config.get('action_representation','absolute')!='absolute' or
            type(release['max_execute_steps']) is not int or
            not config['execute_steps']<=release['max_execute_steps']<=config['prediction_steps'] or
            not 5<=release['minimum_opening_degrees']<=90 or
            release.get('opening_evidence','maximum_joint') not in ('maximum_joint','per_joint')):
            raise ValueError('Invalid learned-release execution contract')
        self.ignored_observation_keys=set(config.get('ignored_observation_keys',[]))
        if self.ignored_observation_keys-set(shapes):
            raise ValueError('Unknown observation key in the shared-policy ablation')
        self.ignore_paper_crease_history=bool(config.get('ignore_paper_crease_history',False))
        if self.ignore_paper_crease_history and ('paper' not in shapes or shapes['paper']%8):
            raise ValueError('Paper history ablation requires xyz/velocity/sin/cos samples')
        width = config['encoder_width']
        self.encoders = nn.ModuleDict({k: nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.SiLU())
                                      for k, n in sorted(shapes.items())})
        self.fusion = nn.Sequential(nn.Linear(width*len(shapes)*config['observation_steps'],
                                             config['condition_width']), nn.LayerNorm(config['condition_width']), nn.SiLU())
        self.unet = ConditionalUnet1D(76, global_cond_dim=config['condition_width'],
            diffusion_step_embed_dim=128, down_dims=config['unet_dims'], cond_predict_scale=True)
        self.completion = nn.Linear(config['condition_width'], 1)
        response = config.get('material_response')
        if response:
            from fold_env.material_response import MaterialEncoder
            self.material_encoder = MaterialEncoder(shapes)
            self.material_projection = nn.Linear(self.material_encoder.width, config['condition_width'],bias=False)
            self.register_buffer('material_mean',torch.zeros(sum(shapes.values())),persistent=False)
            self.register_buffer('material_std',torch.ones(sum(shapes.values())),persistent=False)
            self.material_ablation = None
        # Keep existing parameter order unchanged for explicit optimizer-state
        # migration. The new path initially contributes exactly zero.
        residual=config.get('goal_residual_conditioning')
        if residual:
            if self.ignored_observation_keys & {'paper','goal'}:
                raise ValueError('Residual conditioning cannot bypass a paper/goal ablation')
            n=shapes.get('paper',0)//8
            if not n or shapes['paper']!=8*n or shapes.get('goal')!=8+6*n:
                raise ValueError('Goal residual requires aligned paper/material goal samples')
            if not np.isfinite(residual['scale_m']) or residual['scale_m']<=0:
                raise ValueError('Goal residual scale must be positive and finite')
            hidden=int(residual['hidden_width'])
            if hidden<=0:raise ValueError('Invalid goal residual encoder width')
            self.residual_samples=n
            self.residual_offsets={};offset=0
            for key,size in sorted(shapes.items()):
                self.residual_offsets[key]=offset;offset+=size
            self.register_buffer('residual_obs_mean',torch.zeros(offset),persistent=False)
            self.register_buffer('residual_obs_std',torch.ones(offset),persistent=False)
            self.residual_stats_ready=False
            self.goal_residual_encoder=nn.Sequential(nn.Linear(6*n,hidden),nn.LayerNorm(hidden),nn.SiLU())
            self.goal_residual_projection=nn.Linear(config['observation_steps']*hidden,config['condition_width'])
            nn.init.zeros_(self.goal_residual_projection.weight)
            nn.init.zeros_(self.goal_residual_projection.bias)
        progress=config.get('goal_progress_conditioning')
        if progress:
            from fold_env.goal_progress_features import FEATURE_WIDTH
            if progress.get('version')!='fixed_panel_progress_v1':
                raise ValueError('Unknown geometric progress representation')
            n=shapes.get('paper',0)//8
            if not n or shapes['paper']!=8*n or shapes.get('goal')!=8+6*n:
                raise ValueError('Progress requires aligned paper and goal samples')
            if self.ignored_observation_keys & {'paper','goal'}:
                raise ValueError('Progress cannot bypass paper/goal ablation')
            if min(progress['position_scale_m'],progress['velocity_scale_m_s'])<=0:
                raise ValueError('Progress feature scales must be positive')
            self.progress_samples=n
            self.progress_offsets={};offset=0
            for key,size in sorted(shapes.items()):self.progress_offsets[key]=offset;offset+=size
            self.register_buffer('progress_obs_mean',torch.zeros(offset),persistent=False)
            self.register_buffer('progress_obs_std',torch.ones(offset),persistent=False)
            self.progress_stats_ready=False
            hidden=int(progress['hidden_width'])
            if hidden<=0:raise ValueError('Progress hidden width must be positive')
            self.goal_progress_encoder=nn.Sequential(nn.Linear(FEATURE_WIDTH,hidden),nn.LayerNorm(hidden),nn.SiLU())
            self.goal_progress_projection=nn.Linear(config['observation_steps']*hidden,config['condition_width'])
            nn.init.zeros_(self.goal_progress_projection.weight)
            nn.init.zeros_(self.goal_progress_projection.bias)
        motion=config.get('command_motion_conditioning')
        if motion:
            from fold_env.observation_history import observation_offsets
            if motion.get('version')!='causal_command_secants_v1' or shapes.get('control_targets')!=76:
                raise ValueError('Unknown command motion conditioning')
            if 'control_targets' in self.ignored_observation_keys:
                raise ValueError('Motion branch cannot bypass command-input ablation')
            self.motion_history_offsets=observation_offsets(config['observation_steps'],config.get('observation_offsets'))
            if min(motion['control_period_s'],motion['translation_scale_m_s'],
                   motion['rotation_matrix_scale_s'],motion['joint_scale_rad_s'])<=0:
                raise ValueError('Positive command motion scales required')
            self.motion_control_offset=sum(n for k,n in sorted(shapes.items()) if k<'control_targets')
            self.register_buffer('motion_obs_mean',torch.zeros(76),persistent=False)
            self.register_buffer('motion_obs_std',torch.ones(76),persistent=False)
            self.motion_stats_ready=False
            hidden=int(motion['hidden_width'])
            if hidden<=0:raise ValueError('Invalid motion encoder width')
            self.command_motion_encoder=nn.Sequential(nn.Linear((config['observation_steps']-1)*68,hidden),nn.LayerNorm(hidden),nn.SiLU())
            self.command_motion_projection=nn.Linear(hidden,config['condition_width'])
            nn.init.zeros_(self.command_motion_projection.weight)
            nn.init.zeros_(self.command_motion_projection.bias)
        prediction_type=config.get('prediction_type','epsilon')
        if prediction_type not in ('epsilon','sample'):
            raise ValueError('Supported diffusion targets are epsilon and clean sample')
        options = dict(num_train_timesteps=config['diffusion_train_steps'],
                       beta_schedule='squaredcos_cap_v2', clip_sample=not self.wrist_anchor_residual, prediction_type=prediction_type)
        self.noise = DDPMScheduler(**options)
        self.sampler = DDIMScheduler(**options)
        self.frozen_samplers = None

    def condition(self, observations, prepared=None):
        parts, start = [], 0
        captured=None
        if self.joint_velocity_observation:
            if not self.velocity_stats_ready:
                raise ValueError('Initialize captured velocity normalization statistics')
            captures=(observations[...,self.capture_offset:self.capture_offset+4]
                      *self.capture_std+self.capture_mean)
            # Same eligibility and physical-zero value as the training dropout:
            # each hand must have an attachment throughout the observation window.
            captured=(captures[...,[0,2]]>.5).all(dim=1)
        for key, size in sorted(self.shapes.items()):
            value=observations[..., start:start+size]
            if key in self.ignored_observation_keys:
                value=torch.zeros_like(value)
            elif key=='paper' and self.ignore_paper_crease_history:
                value=value.clone().reshape(*value.shape[:-1],size//8,8)
                # Keep actual material XYZ/velocity. Only the two derived
                # crease-memory coordinates are excluded, in both train/infer.
                value[...,6:8]=0.
                value=value.flatten(-2)
            if key=='hands' and captured is not None and key not in self.ignored_observation_keys:
                value=value.clone()
                velocity=value[...,780:824].reshape(*value.shape[:-1],2,22)
                value[...,780:824]=torch.where(captured[:,None,:,None],
                    self.joint_velocity_zero.reshape(1,1,2,22),velocity).flatten(-2)
            parts.append(self.encoders[key](value))
            start += size
        condition=self.fusion(torch.cat(parts, -1).flatten(1))
        if self.config.get('material_response') and self.material_ablation!='off':
            raw=observations*self.material_std+self.material_mean
            for key in self.ignored_observation_keys:
                raw[...,self.material_encoder.layout[key]]=0
            z=self.material_encoder(raw)
            if self.material_ablation=='shuffle':
                z=z.roll(1,dims=0)
            condition=condition+self.material_projection(z)*self.config['material_response']['scale']
        if self.config.get('goal_residual_conditioning') and not self.ignored_observation_keys & {'paper','goal'}:
            residual=self.goal_residual_encoder(self.goal_residual_features(observations))
            condition=condition+self.goal_residual_projection(residual.flatten(1))
        if self.config.get('goal_progress_conditioning') and not self.ignored_observation_keys & {'paper','goal'}:
            progress=self.goal_progress_encoder(prepared[0] if prepared else self.progress_features(observations))
            condition=condition+self.goal_progress_projection(progress.flatten(1))
        if self.config.get('command_motion_conditioning') and 'control_targets' not in self.ignored_observation_keys:
            motion=self.command_motion_encoder(prepared[1] if prepared else self.motion_features(observations))
            condition=condition+self.command_motion_projection(motion)
        condition=nn.functional.dropout(condition,p=self.conditioning_dropout_probability,training=self.training)
        return condition

    def set_observation_statistics(self, stats):
        if self.config.get('material_response'):
            self.material_mean.copy_(torch.as_tensor(stats['obs_mean']))
            self.material_std.copy_(torch.as_tensor(stats['obs_std']))
        if self.wrist_anchor_residual:
            begin=self.anchor_control_offset
            for name,key in [('anchor_obs_mean','obs_mean'),('anchor_obs_std','obs_std'),
                             ('anchor_action_mean','action_mean'),('anchor_action_scale','action_scale'),
                             ('anchor_active','action_active')]:
                destination=getattr(self,name)
                value=torch.as_tensor(stats[key],device=destination.device,dtype=destination.dtype)
                if key.startswith('obs_'):value=value[begin:begin+76]
                if value.shape!=destination.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid wrist anchor statistics')
                if key in ('obs_std','action_scale') and (value<=0).any():
                    raise ValueError('Nonpositive wrist anchor normalization scale')
                destination.copy_(value)
            self.anchor_stats_ready=True
        if self.joint_velocity_observation:
            offset=0;offsets={}
            for key,size in sorted(self.shapes.items()):offsets[key]=offset;offset+=size
            mean=torch.as_tensor(stats['obs_mean'],device=self.capture_mean.device,dtype=self.capture_mean.dtype)
            std=torch.as_tensor(stats['obs_std'],device=self.capture_mean.device,dtype=self.capture_mean.dtype)
            if mean.shape!=(offset,) or std.shape!=(offset,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
                raise ValueError('Invalid captured velocity normalization statistics')
            begin=offsets['grasp_assist'];velocity=offsets['hands']+780
            self.capture_mean.copy_(mean[begin:begin+4])
            self.capture_std.copy_(std[begin:begin+4])
            self.joint_velocity_zero.copy_(-mean[velocity:velocity+44]/std[velocity:velocity+44])
            self.velocity_stats_ready=True
        if self.config.get('goal_residual_conditioning'):
            for name,key in [('residual_obs_mean','obs_mean'),('residual_obs_std','obs_std')]:
                target=getattr(self,name)
                value=torch.as_tensor(stats[key],device=target.device,dtype=target.dtype)
                if value.shape!=target.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid goal residual normalization statistics')
                if key=='obs_std' and (value<=0).any():raise ValueError('Nonpositive observation scale')
                target.copy_(value)
            self.residual_stats_ready=True
        if self.config.get('goal_progress_conditioning'):
            for name,key in [('progress_obs_mean','obs_mean'),('progress_obs_std','obs_std')]:
                target=getattr(self,name)
                value=torch.as_tensor(stats[key],device=target.device,dtype=target.dtype)
                if value.shape!=target.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid progress observation statistics')
                if key=='obs_std' and (value<=0).any():raise ValueError('Nonpositive progress scale')
                target.copy_(value)
            self.progress_stats_ready=True
        if self.config.get('command_motion_conditioning'):
            begin=self.motion_control_offset
            for name,key in [('motion_obs_mean','obs_mean'),('motion_obs_std','obs_std')]:
                target=getattr(self,name)
                value=torch.as_tensor(stats[key],device=target.device,dtype=target.dtype)[begin:begin+76]
                if value.shape!=target.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid motion observation statistics')
                if key=='obs_std' and (value<=0).any():raise ValueError('Nonpositive motion observation scale')
                target.copy_(value)
            self.motion_stats_ready=True

    def motion_features(self,observations):
        from fold_env.command_motion_features import command_motion_features
        if not self.motion_stats_ready:raise ValueError('Initialize command motion statistics')
        begin=self.motion_control_offset;c=self.config['command_motion_conditioning']
        commands=observations[...,begin:begin+76]*self.motion_obs_std+self.motion_obs_mean
        return command_motion_features(commands,self.motion_history_offsets,c['control_period_s'],
            c['translation_scale_m_s'],c['rotation_matrix_scale_s'],c['joint_scale_rad_s'])

    def progress_features(self, observations):
        from fold_env.goal_progress_features import goal_progress_features
        if not self.progress_stats_ready:
            raise ValueError('Initialize progress observation statistics')
        n=self.progress_samples;po=self.progress_offsets['paper'];go=self.progress_offsets['goal']
        paper=(observations[...,po:po+8*n]*self.progress_obs_std[po:po+8*n]
               +self.progress_obs_mean[po:po+8*n]).reshape(*observations.shape[:-1],n,8)
        goal=(observations[...,go:go+8+6*n]*self.progress_obs_std[go:go+8+6*n]
              +self.progress_obs_mean[go:go+8+6*n])
        cfg=self.config['goal_progress_conditioning']
        return goal_progress_features(paper,goal,cfg['position_scale_m'],cfg['velocity_scale_m_s'])

    def goal_residual_features(self, observations):
        if not self.residual_stats_ready:
            raise ValueError('Initialize goal residual statistics from the checkpoint/training split')
        n=self.residual_samples;po=self.residual_offsets['paper'];go=self.residual_offsets['goal']
        paper=(observations[...,po:po+8*n]*self.residual_obs_std[po:po+8*n]
               +self.residual_obs_mean[po:po+8*n]).reshape(*observations.shape[:-1],n,8)[...,:3]
        goal=(observations[...,go:go+8+6*n]*self.residual_obs_std[go:go+8+6*n]
              +self.residual_obs_mean[go:go+8+6*n])
        target=goal[...,8+3*n:].reshape(*observations.shape[:-1],n,3)
        delta=(target-paper)/self.config['goal_residual_conditioning']['scale_m']
        moving=goal[...,8:8+n].clamp(0,1)[...,None]
        fixed=goal[...,8+n:8+2*n].clamp(0,1)[...,None]
        return torch.cat([delta*moving,delta*fixed],dim=-1).flatten(-2)

    def wrist_anchor(self, obs):
        """Normalized absolute current wrist poses; zero for all finger entries."""
        if not self.anchor_stats_ready:
            raise ValueError('Initialize wrist anchor statistics before training or prediction')
        begin=self.anchor_control_offset
        command=obs[:,-1,begin:begin+76]*self.anchor_obs_std+self.anchor_obs_mean
        anchor=(command-self.anchor_action_mean)/self.anchor_action_scale
        mask=anchor.new_zeros(76);mask[:16]=1;mask[38:54]=1
        return anchor[:,None]*(mask*self.anchor_active)

    def loss(self, obs, actions, done, active, diagnostic_timestep=None, verified_steps=None, prepared=None):
        cond = self.condition(obs,prepared)
        absolute_actions=actions
        anchor=self.wrist_anchor(obs) if self.wrist_anchor_residual else None
        if anchor is not None:actions=actions-anchor
        noise = torch.randn_like(actions)
        if diagnostic_timestep is None:
            steps = torch.randint(self.config['diffusion_train_steps'], (len(obs),), device=obs.device)
            probability=float(self.config.get('training_high_noise_probability',0.))
            if self.training and probability:
                minimum=int(self.config.get('training_high_noise_min_timestep',90))
                if not 0<=probability<=1 or not 0<=minimum<self.config['diffusion_train_steps']:
                    raise ValueError('Invalid training-only high-noise sampling configuration')
                selected=torch.rand(len(obs),device=obs.device)<probability
                high=torch.randint(minimum,self.config['diffusion_train_steps'],(len(obs),),device=obs.device)
                steps=torch.where(selected,high,steps)
        else:
            if not 0<=diagnostic_timestep<self.config['diffusion_train_steps']:
                raise ValueError('Diagnostic timestep outside diffusion schedule')
            steps=torch.full((len(obs),),int(diagnostic_timestep),device=obs.device,dtype=torch.long)
        noisy = self.noise.add_noise(actions, noise, steps)
        if verified_steps is not None:
            # Short corrective snippets have no expert suffix. Supply independent
            # noise outside their verified prefix, never a fabricated target.
            valid_steps=torch.arange(actions.shape[1],device=actions.device)[None,:,None]<verified_steps[:,None,None]
            noisy=torch.where(valid_steps,noisy,noise)
        if self.training and self.config.get('bf16_unet') and noisy.is_cuda:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                predicted = self.unet(noisy, steps, global_cond=cond).float()
        else:
            predicted = self.unet(noisy, steps, global_cond=cond)
        target=actions if self.config.get('prediction_type','epsilon')=='sample' else noise
        dimensions=active.clone()
        translation_weight=float(self.config.get('action_loss_translation_weight',1.))
        first_weight=float(self.config.get('action_loss_first_weight',1.))
        if self.training:
            first_weight=float(self.config.get('training_action_loss_first_weight',first_weight))
        if min(translation_weight,first_weight)<=0:
            raise ValueError('Action loss weights must be positive')
        for start in (3,41):
            dimensions[start:start+12:4]*=translation_weight
        first_steps=int(self.config.get('action_loss_first_steps',1))
        if not 1<=first_steps<=actions.shape[1]:raise ValueError('Invalid weighted execution horizon')
        times=actions.new_ones((1,actions.shape[1],1));times[:,:first_steps]=first_weight
        weights=dimensions*times
        opening_weight=float(self.config.get('action_loss_opening_weight',1.))
        motion_weight=float(self.config.get('action_loss_hand_motion_weight',1.)) if self.training else 1.
        if opening_weight<1:raise ValueError('Opening weight must be at least one')
        if motion_weight<1:raise ValueError('Hand motion weight must be at least one')
        if opening_weight>1 or motion_weight>1:
            if anchor is None or self.config.get('prediction_type')!='sample':
                raise ValueError('Opening emphasis requires initialized clean wrist-anchor policy')
            # A window starts with a closing/closed hand and later commands a
            # fully open palm. Boost those actual release labels, not all the
            # easy open-hand frames. Fingers remain absolute in the residual.
            begin=self.anchor_control_offset
            current=obs[:,-1,begin:begin+76]*self.anchor_obs_std+self.anchor_obs_mean
            physical=absolute_actions*self.anchor_action_scale+self.anchor_action_mean
            weights=weights.expand(len(obs),-1,-1).clone()
            for side in (0,38):
                joints=slice(side+16,side+38)
                release=(current[:,joints].abs().amax(-1)>torch.pi/12)[:,None]
                release=release&(physical[...,joints].abs().amax(-1)<torch.pi/36)
                weights[...,joints]*=torch.where(release,opening_weight,1.)[...,None]
                if motion_weight>1:
                    end=int(self.config.get('execute_steps',first_steps))
                    moving=(physical[:,:end,joints]-current[:,None,joints]).abs().amax(-1)>torch.pi/360
                    weights[:,:end,joints]*=torch.where(moving,motion_weight,1.)[...,None]
        if verified_steps is not None:
            weights=weights*valid_steps
        diffusion = ((predicted-target).square()*weights).sum() / (weights.expand_as(actions).sum().clamp_min(1))
        if verified_steps is not None:
            return diffusion,dict(diffusion=diffusion)
        # Keep the auxiliary head's own learning rate and forward values intact;
        # optionally limit its gradient into the action-conditioning encoders.
        completion_scale=float(self.config.get('completion_encoder_gradient_scale',1.))
        if not 0<=completion_scale<=1:
            raise ValueError('Completion encoder gradient scale must lie within0..1')
        completion_cond=cond.detach()+completion_scale*(cond-cond.detach())
        completion = nn.functional.binary_cross_entropy_with_logits(self.completion(completion_cond).squeeze(-1), done)
        return diffusion + self.config['completion_weight']*completion, dict(diffusion=diffusion, completion=completion)

    def forward(self, obs, actions, done, active):
        return self.loss(obs, actions, done, active)

    @torch.no_grad()
    def predict(self, obs, generator=None, action_active=None):
        cond = self.condition(obs)
        samples=int(self.config.get('inference_samples',1))
        if not 1<=samples<=16:
            raise ValueError('Inference sample count must be within 1..16')
        diffusion_cond=cond.repeat_interleave(samples,dim=0) if samples>1 else cond
        sample = torch.randn((len(obs)*samples, self.config['prediction_steps'], 76), device=obs.device, generator=generator)
        active=torch.as_tensor(action_active,device=obs.device).bool() if action_active is not None else None
        self.sampler.set_timesteps(self.config['diffusion_inference_steps'], device=obs.device)
        if self.frozen_samplers is not None:
            from fold_env.response_inference import FrozenSampler
            if len(sample) not in self.frozen_samplers:
                self.frozen_samplers[len(sample)]=FrozenSampler(self,sample,diffusion_cond,active)
                candidate=self.frozen_samplers[len(sample)](sample,diffusion_cond,active)
                reference=self.denoise(sample,diffusion_cond,active)
                torch.testing.assert_close(candidate,reference,rtol=0,atol=1e-6)
                sample=reference
            else:
                sample=self.frozen_samplers[len(sample)](sample,diffusion_cond,active)
        else:
            sample=self.denoise(sample,diffusion_cond,active)
        if active is not None:
            sample=torch.where(active,sample,torch.zeros_like(sample))
        if samples>1:
            sample=sample.reshape(len(obs),samples,self.config['prediction_steps'],76).mean(dim=1)
        if self.wrist_anchor_residual:
            sample=sample+self.wrist_anchor(obs)
        return sample, self.completion(cond).sigmoid().squeeze(-1)

    def denoise(self,sample,diffusion_cond,active):
        fixed_noise=sample
        alpha=self.sampler.alphas_cumprod.to(sample.device) if active is not None else None
        for timestep in self.sampler.timesteps:
            if active is not None:
                # Constant coordinates use their known forward marginal.
                sample=torch.where(active,sample,fixed_noise*(1-alpha[timestep]).sqrt())
            prediction=self.unet(sample,timestep,global_cond=diffusion_cond)
            sample=self.sampler.step(prediction,timestep,sample,eta=0.0).prev_sample
        return sample


class DiffusionActor:
    def __init__(self, checkpoint, device='cpu', seed=0, held_execution=None, free_execution=None,
                 joint_velocity_observation=None, joint_speed_limit_rad_s=None, release_execution=None,
                 regression_runtime=None, command_timing=None, execution_dt=None):
        self.saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if self.saved['architecture'] != 'shared_diffusion_unet_v1':
            raise ValueError('Not a shared diffusion checkpoint')
        self.device = torch.device(device)
        self.config = dict(self.saved['config'])
        if command_timing is not None:
            if self.config.get('action_representation','absolute')!='absolute':
                raise ValueError('Waypoint timing requires absolute learned commands')
            self.config['command_timing']=dict(command_timing)
        if self.config.get('command_motion_conditioning') and not np.isclose(
                self.config['command_motion_conditioning']['control_period_s'],
                self.saved['control_contract']['dt']*self.config['control_stride']):
            raise ValueError('Saved command-rate period differs from native control contract')
        if regression_runtime is not None:
            from fold_env.regression_evaluation import frozen_actor_config
            self.config = frozen_actor_config(self.config, regression_runtime,
                self.saved.get('observation_history_migration'))
        if release_execution is not None:
            from fold_env.held_chunk_execution import aligned_release_execution
            self.config['adaptive_release_execution']=aligned_release_execution(
                self.config.get('adaptive_release_execution'),release_execution)
        if joint_speed_limit_rad_s is not None:
            from fold_env.policy_control import with_joint_speed_limit
            self.config['deployment_limits']=with_joint_speed_limit(
                self.config.get('deployment_limits'),joint_speed_limit_rad_s)
        if joint_velocity_observation is not None:
            self.config['joint_velocity_observation']=joint_velocity_observation
        self.held_execution = held_execution
        self.free_execution = free_execution
        if held_execution is not None:
            if self.config.get('action_representation','absolute')!='absolute':
                raise ValueError('Held execution requires absolute learned commands')
            from fold_env.held_chunk_execution import held_execution_limit
            held_execution_limit(np.zeros((self.config['prediction_steps'],76)),
                                 self.config['execute_steps'],held_execution,False)
        if free_execution is not None:
            if self.config.get('action_representation','absolute')!='absolute':
                raise ValueError('Free execution requires absolute learned commands')
            from fold_env.held_chunk_execution import free_execution_limit
            free_execution_limit(np.zeros((self.config['prediction_steps'],76)),
                                 self.config['execute_steps'],free_execution,False)
        self.control_contract = dict(self.saved['control_contract'])
        if execution_dt is not None:
            period = self.control_contract['dt']*self.config['control_stride']
            stride = round(period/execution_dt) if execution_dt>0 else 0
            if not .005<=execution_dt<=.02 or stride<1 or not np.isclose(stride*execution_dt,period):
                raise ValueError('Execution dt must preserve the trained observation/waypoint period')
            self.control_contract['dt'] = float(execution_dt)
            self.config['control_stride'] = stride
        self.model = SharedDiffusion(self.config, self.saved['shapes']).to(device)
        self.model.set_observation_statistics(self.saved['stats'])
        self.model.load_state_dict(self.saved['ema'])
        self.model.eval()
        self.stats = self.saved['stats']
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.reset()

    def reset(self):
        from fold_env.observation_history import observation_offsets
        self.observation_offsets=observation_offsets(self.config['observation_steps'],self.config.get('observation_offsets'))
        self.history = deque(maxlen=1-self.observation_offsets[0])
        self.tick, self.last_goal, self.chunk, self.chunk_index = 0, None, None, 0
        self.previous_action=np.zeros(56)
        self.execution_limit=self.config['execute_steps']
        self.release_committed=False
        self.held_committed=False
        self.held_bimanual_committed=False
        self.free_committed=False
        self.plan_metadata={}
        self.command_deadline=0
        self.command_replan_at_deadline=False

    @torch.no_grad()
    def act(self, observation, execution_context=None):
        stride = self.config['control_stride']
        changed = self.last_goal is None or not np.array_equal(self.last_goal, observation['goal'])
        if changed:
            self.reset()
            self.last_goal = observation['goal'].copy()
        if self.tick % stride == 0:
            release_config=self.config.get('adaptive_release_execution')
            release_ready=bool((execution_context or {}).get('fold_stable',False))
            held_ready=bool((execution_context or {}).get('held_fold',False)) and not release_ready
            free_ready=bool((execution_context or {}).get('free_open',False))
            if self.free_committed and not free_ready:
                self.chunk=None
                self.free_committed=False
            held_bimanual=bool((execution_context or {}).get('held_bimanual',False))
            if self.held_committed and (not held_ready or
                    held_bimanual != self.held_bimanual_committed):
                self.chunk=None
                self.held_committed=False
            release_continuable = (bool((execution_context or {}).get('release_continuation_allowed',False))
                                   if release_config and release_config.get('continuation_guard')
                                   else release_ready)
            if self.release_committed and not release_continuable:
                # A changed physical state invalidates the longer open-loop
                # horizon. Replan at the next ordinary policy tick.
                self.chunk=None
                self.release_committed=False
            canonical = canonical_observation(observation)
            if {k: int(np.size(v)) for k,v in canonical.items()} != self.saved['shapes']:
                raise ValueError('Live observation schema differs from training')
            vector = np.concatenate([canonical[k] for k in sorted(canonical)])
            vector = np.clip((vector-self.stats['obs_mean'])/self.stats['obs_std'], -10, 10)
            if not self.history:
                self.history.extend([vector.copy() for _ in range(self.history.maxlen-1)])
            self.history.append(vector)
            timing=self.config.get('command_timing')
            command_due=self.chunk is None or not timing or self.tick>=self.command_deadline
            if timing and self.tick>=self.command_deadline and self.command_replan_at_deadline:
                self.chunk=None
            if self.chunk is None or (command_due and self.chunk_index >= self.execution_limit):
                selected=np.stack(self.history)[np.asarray(self.observation_offsets)-1]
                obs = torch.as_tensor(selected[None], device=self.device)
                mask=self.stats['action_active'] if self.config.get('condition_constant_actions',False) else None
                predicted, done = self.model.predict(obs, self.generator,action_active=mask)
                self.chunk = predicted[0].cpu().numpy()
                self.command_anchor=canonical['control_targets'].copy()
                self.chunk_index = 0
                self.done = float(done[0])
                self.execution_limit=self.config['execute_steps']
                self.release_committed=False
                self.held_committed=False
                self.held_bimanual_committed=False
                self.free_committed=False
                release_evidence=None
                if self.free_execution and free_ready:
                    from fold_env.held_chunk_execution import free_execution_limit
                    commands=self.chunk*self.stats['action_scale']*self.stats['action_active']+self.stats['action_mean']
                    self.execution_limit=free_execution_limit(commands,self.config['execute_steps'],
                                                              self.free_execution,free_ready)
                    self.free_committed=self.execution_limit>self.config['execute_steps']
                if self.held_execution and held_ready:
                    from fold_env.held_chunk_execution import held_execution_limit
                    commands=self.chunk*self.stats['action_scale']*self.stats['action_active']+self.stats['action_mean']
                    self.execution_limit=held_execution_limit(commands,self.config['execute_steps'],
                                                              self.held_execution,held_ready,
                                                              both_hands=held_bimanual)
                    self.held_committed=self.execution_limit>self.config['execute_steps']
                    self.held_bimanual_committed=self.held_committed and held_bimanual
                if release_config and release_ready and release_continuable:
                    if self.config.get('action_representation','absolute')!='absolute':
                        raise ValueError('Adaptive release requires absolute learned commands')
                    limit=int(release_config['max_execute_steps'])
                    if not self.config['execute_steps']<=limit<=self.config['prediction_steps']:
                        raise ValueError('Adaptive release horizon exceeds the learned plan')
                    commands=self.chunk*self.stats['action_scale']*self.stats['action_active']+self.stats['action_mean']
                    peaks=np.stack([np.max(np.abs(commands[:,i+16:i+38]),axis=1) for i in (0,38)],axis=1)
                    opens=(peaks[0]>np.deg2rad(45)) & (peaks[limit-1]<peaks[0]-np.deg2rad(release_config['minimum_opening_degrees']))
                    if release_config.get('opening_evidence')=='per_joint':
                        # Fingers can open sequentially while the thumb remains
                        # flexed. A hand's maximum angle hides that learned
                        # release intention. Only select a longer existing plan;
                        # never replace any predicted joint command.
                        joints=np.stack([commands[:,i+16:i+38] for i in (0,38)],axis=1)
                        opening=np.abs(joints[0])-np.abs(joints[limit-1])
                        opens=(peaks[0]>np.deg2rad(45)) & (opening.max(axis=1)>np.deg2rad(release_config['minimum_opening_degrees']))
                    release_evidence=dict(first_peak_degrees=np.rad2deg(peaks[0]).tolist(),
                                          last_peak_degrees=np.rad2deg(peaks[limit-1]).tolist(),
                                          opening_hands=opens.tolist())
                    if release_config.get('opening_evidence')=='per_joint':
                        release_evidence.update(opening_evidence='per_joint',
                            maximum_joint_opening_degrees=np.rad2deg(opening.max(axis=1)).tolist(),
                            opening_joint_indices=opening.argmax(axis=1).tolist())
                    if opens.any():
                        self.execution_limit=limit
                        self.release_committed=True
                self.plan_metadata=dict(tick=self.tick,execution_steps=self.execution_limit,
                                        held_goal_replan=bool((execution_context or {}).get('held_goal_replan',False)),
                                        release_committed=self.release_committed,
                                        held_committed=self.held_committed,
                                        free_committed=self.free_committed,
                                        release_continuation_allowed=release_continuable,
                                        fold_stable=release_ready,release_evidence=release_evidence)
            if command_due:
                self.command = (self.chunk[self.chunk_index]*self.stats['action_scale']*self.stats['action_active']
                                + self.stats['action_mean'])
                if self.config.get('action_representation','absolute')=='delta_command':
                    deltas=(self.chunk[:self.chunk_index+1]*self.stats['action_scale']*self.stats['action_active']
                            +self.stats['action_mean'])
                    self.command=self.command_anchor+deltas.sum(axis=0)
                self.chunk_index += 1
                if timing:
                    from fold_env.command_timing import waypoint_duration
                    control=getattr(self,'control_contract',self.saved['control_contract'])
                    target=transform_commands(self.command,observation['goal_world_frame'].reshape(4,4),True)
                    duration=waypoint_duration(observation['control_targets'],target,control['action_scale'],
                        control['dt'],stride,self.config.get('deployment_limits'),timing)
                    self.command_deadline=self.tick+duration['steps']
                    self.command_replan_at_deadline=duration['replan_at_deadline']
                    self.plan_metadata['command_timing']=dict(waypoint_index=self.chunk_index-1,
                        start_tick=self.tick,deadline_tick=self.command_deadline,**duration)
        frame = observation['goal_world_frame'].reshape(4, 4)
        world_command = transform_commands(self.command, frame, True)
        control = getattr(self,'control_contract',self.saved['control_contract'])
        seconds = (stride-self.tick % stride)*control['dt']
        if self.config.get('command_timing'):
            seconds=max(1,self.command_deadline-self.tick)*control['dt']
        action = command_velocity(observation['control_targets'], world_command, control['action_scale'], seconds)
        if self.config.get('deployment_limits'):
            from fold_env.policy_control import bounded_policy_action
            action=bounded_policy_action(action,self.previous_action,control['action_scale'],
                                         control['dt'],self.config['deployment_limits'])
        self.previous_action=action.copy()
        self.tick += 1
        return np.clip(action, -1, 1), self.done
