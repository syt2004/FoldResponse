"""Training-only small recovery perturbations; never new physical demonstrations."""
import torch


class HeldHandObservationJitter:
    """Training-only sensor uncertainty for grasp phases, with fixed labels.

    The legacy v1 applies a common rigid bias to the wrist target and all 23
    observed bodies. The sensor-only v2 keeps the exact issued commands intact
    and perturbs only measured hand states throughout the history. Commands
    are software state, not noisy measurements. Optionally mask joint velocity.
    Paper, goal, attachment flags and future robot commands are untouched. These
    noisy observations are regularization, never claimed executed transitions.
    Deployment continues to use the native, unmodified observations.
    An optional extension includes closed, unattached hands: the pinch can
    release before the fingers finish opening. Open free hands stay excluded.
    """
    def __init__(self, shapes, stats, config):
        if shapes.get('hands')!=824 or shapes.get('control_targets')!=76 or shapes.get('grasp_assist')!=4:
            raise ValueError('Expected dual Sharpa observation layout')
        version=config.get('version')
        if version not in ('captured_proprioception_v1','captured_sensors_known_commands_v2'):
            raise ValueError('Unsupported captured-hand augmentation')
        self.preserve_issued_commands=version=='captured_sensors_known_commands_v2'
        self.radius=float(config['translation_m'])
        self.angle=float(config['rotation_degrees'])*torch.pi/180
        self.probability=float(config['probability'])
        self.velocity_dropout=float(config['velocity_dropout_probability'])
        self.joint_angle=float(config.get('joint_position_degrees',0.))*torch.pi/180
        self.include_closed_uncaptured=config.get('include_closed_uncaptured',False)
        if type(self.include_closed_uncaptured) is not bool:
            raise ValueError('Closed-hand augmentation eligibility must be boolean')
        if not (0<self.radius<=.03 and 0<=self.angle<=5*torch.pi/180 and
                0<=self.probability<=1 and 0<=self.velocity_dropout<=1 and 0<=self.joint_angle<=2*torch.pi/180):
            raise ValueError('Captured observation uncertainty exceeds declared bounds')
        self.stats=stats
        offsets={};offset=0
        for key,size in sorted(shapes.items()):offsets[key]=offset;offset+=size
        self.sides=[]
        for side in range(2):
            item=dict(grasp=offsets['grasp_assist']+2*side,
                bodies=slice(offsets['hands']+368*side,offsets['hands']+368*(side+1)),
                wrist=slice(offsets['control_targets']+38*side,offsets['control_targets']+38*side+16),
                joints=slice(offsets['hands']+736+22*side,offsets['hands']+736+22*(side+1)),
                velocity=slice(offsets['hands']+780+22*side,offsets['hands']+780+22*(side+1)))
            if self.joint_angle:
                import json
                import numpy as np
                from pathlib import Path
                source=Path(__file__).resolve().parents[1]/'outputs/validation/sharpa_dynamics'/('left' if side==0 else 'right')
                meta=json.loads(source.with_suffix('.json').read_text())
                with np.load(source.with_suffix('.npz')) as archive:
                    rest=np.stack([archive[f'body{i}_transform'] for i in range(23)])
                if len(meta['joints'])!=22 or meta['root_body']!=0:
                    raise ValueError('Unexpected articulated Sharpa topology')
                parents=[j['parent'] for j in meta['joints']];children=[j['child'] for j in meta['joints']]
                seen={0};depth={0:0};layers={}
                for ji,(parent,child) in enumerate(zip(parents,children)):
                    if parent not in seen or child in seen:raise ValueError('Expected topologically ordered joints')
                    seen.add(child);depth[child]=depth[parent]+1
                    layers.setdefault(depth[child],[]).append(ji)
                axis=torch.as_tensor(np.stack([rest[j['child'],:3,:3].T@np.asarray(j['axis_world']) for j in meta['joints']]),device=stats['obs_mean'].device,dtype=stats['obs_mean'].dtype)
                skew=axis.new_zeros((22,3,3))
                skew[:,0,1]=-axis[:,2];skew[:,0,2]=axis[:,1]
                skew[:,1,0]=axis[:,2];skew[:,1,2]=-axis[:,0]
                skew[:,2,0]=-axis[:,1];skew[:,2,1]=axis[:,0]
                def ids(values):
                    return torch.tensor(values,device=axis.device,dtype=torch.long)
                item.update(parents=ids(parents),children=ids(children),skew=skew,
                    layers=[(ids(js),ids([parents[j] for j in js]),ids([children[j] for j in js]))
                            for _,js in sorted(layers.items())])
            self.sides.append(item)

    def __call__(self, observations, actions):
        obs=observations.clone();s=self.stats
        for idx in self.sides:
            grasp=observations[...,idx['grasp']]*s['obs_std'][idx['grasp']]+s['obs_mean'][idx['grasp']]
            captured=(grasp>.5).all(1)
            eligible=captured
            if self.include_closed_uncaptured:
                joints=observations[...,idx['joints']]*s['obs_std'][idx['joints']]+s['obs_mean'][idx['joints']]
                closed=(joints.abs().amax(-1)>45*torch.pi/180).all(1)
                eligible=eligible|closed
            chosen=eligible&(torch.rand(len(obs),device=obs.device)<self.probability)
            axis=torch.randn((len(obs),3),device=obs.device)
            axis/=axis.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            angle=torch.rand(len(obs),device=obs.device)*self.angle*chosen
            skew=obs.new_zeros((len(obs),3,3))
            skew[:,0,1]=-axis[:,2];skew[:,0,2]=axis[:,1]
            skew[:,1,0]=axis[:,2];skew[:,1,2]=-axis[:,0]
            skew[:,2,0]=-axis[:,1];skew[:,2,1]=axis[:,0]
            rotation=torch.eye(3,device=obs.device)[None]+angle.sin()[:,None,None]*skew+(1-angle.cos())[:,None,None]*(skew@skew)
            delta=torch.randn((len(obs),3),device=obs.device)
            delta/=delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            delta*=torch.rand((len(obs),1),device=obs.device)*self.radius*chosen[:,None]
            shape=obs.shape[:2]
            poses=(observations[...,idx['bodies']]*s['obs_std'][idx['bodies']]+s['obs_mean'][idx['bodies']]).reshape(*shape,23,4,4)
            wrist=(observations[...,idx['wrist']]*s['obs_std'][idx['wrist']]+s['obs_mean'][idx['wrist']]).reshape(*shape,4,4)
            center=wrist[:,-1,:3,3].clone()
            poses[...,:3,3]=torch.einsum('bij,btkj->btki',rotation,poses[...,:3,3]-center[:,None,None])+center[:,None,None]+delta[:,None,None]
            poses[...,:3,:3]=rotation[:,None,None]@poses[...,:3,:3]
            wrist[...,:3,3]=torch.einsum('bij,btj->bti',rotation,wrist[...,:3,3]-center[:,None])+center[:,None]+delta[:,None]
            wrist[...,:3,:3]=rotation[:,None]@wrist[...,:3,:3]
            if self.joint_angle:
                # Perturb the sensed joint angles and their entire descendant
                # body chains together. Preserve existing affine deviations;
                # do not replace the measured hand by an ideal FK skeleton.
                bias=(torch.rand((len(obs),22),device=obs.device)*2-1)*self.joint_angle*chosen[:,None]
                original=poses.clone()
                # Valid native hand transforms are invertible. solve_ex avoids
                # the per-batch CUDA-to-CPU error-check synchronization; the
                # trainer still rejects nonfinite loss before any
                # optimizer update.
                relative=torch.linalg.solve_ex(original[:,:,idx['parents']],
                    original[:,:,idx['children']],check_errors=False).result
                spin=torch.eye(4,device=obs.device).repeat(len(obs),22,1,1)
                skew=idx['skew']
                spin[...,:3,:3]+=bias.sin()[...,None,None]*skew+(1-bias.cos())[...,None,None]*(skew@skew)
                # Independent fingers at the same depth share GPU launches.
                for ji,parent,child in idx['layers']:
                    poses[:,:,child]=poses[:,:,parent]@relative[:,:,ji]@spin[:,None,ji]
                obs[...,idx['joints']]=observations[...,idx['joints']]+bias[:,None]/s['obs_std'][idx['joints']]
            for key,value in [('bodies',poses.flatten(2)),('wrist',wrist.flatten(2))]:
                if key=='wrist' and self.preserve_issued_commands:
                    continue
                changed=(value-s['obs_mean'][idx[key]])/s['obs_std'][idx[key]]
                obs[...,idx[key]]=torch.where(chosen[:,None,None],changed,observations[...,idx[key]])
            masked=eligible&(torch.rand(len(obs),device=obs.device)<self.velocity_dropout)
            zero=-s['obs_mean'][idx['velocity']]/s['obs_std'][idx['velocity']]
            obs[...,idx['velocity']]=torch.where(masked[:,None,None],zero,observations[...,idx['velocity']])
        return obs,actions


class HeldPaperObservationJitter:
    """Smooth material-point measurement bias during captured-paper windows.

    This is sensor regularization, NOT a fabricated physical demonstration.
    One spatial bias field is shared across the entire causal history, so its
    temporal derivative is zero; velocities and all action labels stay intact.
    """
    def __init__(self,shapes,stats,config):
        version=config.get('version')
        if version not in ('captured_material_bias_v1','captured_multiscale_material_bias_v2'):
            raise ValueError('Unknown paper uncertainty model')
        self.radius=float(config['radius_m']);self.probability=float(config['probability'])
        if not 0<self.radius<=.03 or not 0<=self.probability<=1:raise ValueError('Invalid bounded paper observation uncertainty')
        self.minimum_radius_fraction=float(config.get('minimum_radius_fraction',0.))
        if not 0<=self.minimum_radius_fraction<1:raise ValueError('Invalid paper bias radius distribution')
        if version=='captured_material_bias_v1' and self.minimum_radius_fraction:
            raise ValueError('Changed radius distribution requires explicit v2 bias configuration')
        n=shapes.get('paper',0)//8
        if not n or shapes['paper']!=8*n or shapes.get('material_uv')!=2*n or shapes.get('grasp_assist')!=4:
            raise ValueError('Paper bias requires material-aligned observations and capture flags')
        offsets={};offset=0
        for key,size in sorted(shapes.items()):offsets[key]=offset;offset+=size
        self.n=n;self.stats=stats;self.paper=offsets['paper'];self.grasp=offsets['grasp_assist']
        uv=stats['obs_mean'][offsets['material_uv']:offsets['material_uv']+2*n].reshape(n,2)
        centered=(uv-uv.amin(0))/(uv.amax(0)-uv.amin(0)).clamp_min(1e-6)*2-1
        u,v=centered.unbind(-1)
        self.basis=torch.stack([torch.ones_like(u),u,v,u*v,(torch.pi*u).sin(),(torch.pi*v).sin()],-1)
        if version=='captured_multiscale_material_bias_v2':
            frequencies=config.get('frequencies',[1,2,4])
            if not frequencies or any(type(f) is not int or not 1<=f<=8 for f in frequencies) or len(set(frequencies))!=len(frequencies):
                raise ValueError('Invalid multiscale material frequencies')
            waves=[]
            for frequency in frequencies:
                for uv in (u,v):
                    waves.extend([(torch.pi*frequency*uv).sin(),(torch.pi*frequency*uv).cos()])
            self.basis=torch.stack([torch.ones_like(u),u,v,u*v,*waves],-1)

    def __call__(self,observations,actions):
        s=self.stats;g=slice(self.grasp,self.grasp+4)
        capture=observations[...,g]*s['obs_std'][g]+s['obs_mean'][g]
        eligible=(capture[...,::2]>.5).any(-1).all(1)
        eligible&=torch.rand(len(observations),device=observations.device)<self.probability
        coefficients=torch.randn(len(observations),self.basis.shape[1],3,device=observations.device)
        bias=torch.einsum('nk,bkc->bnc',self.basis,coefficients)
        bias/=bias.norm(dim=-1).amax(-1,keepdim=True).clamp_min(1e-9)[...,None]
        radius=(self.minimum_radius_fraction+(1-self.minimum_radius_fraction)*
                torch.rand(len(observations),device=observations.device))*self.radius*eligible
        bias*=radius[:,None,None]
        result=observations.clone();sl=slice(self.paper,self.paper+8*self.n)
        points=result[...,sl].reshape(*observations.shape[:2],self.n,8)
        std=s['obs_std'][sl].reshape(self.n,8)[...,:3]
        points[...,:3]+=bias[:,None]/std
        return result,actions


class HeldPaperVelocityJitter:
    """Training-only uncertainty in instantaneous paper velocity measurements.

    Positions, grasp flags, commands and action labels are unchanged. A spatial
    velocity bias is shared across the observed history; optional measurement
    dropout uses physical zero, not the normalized feature mean. No simulated
    transition is fabricated and inference still observes native velocity.
    """
    def __init__(self,shapes,stats,config):
        if config.get('version')!='captured_paper_velocity_v1':raise ValueError('Unknown paper velocity uncertainty')
        self.radius=float(config['radius_m_s']);self.probability=float(config['noise_probability'])
        self.dropout=float(config['dropout_probability'])
        if not 0<self.radius<=.05 or not 0<=self.probability<=1 or not 0<=self.dropout<=1-self.probability:
            raise ValueError('Invalid paper velocity uncertainty bounds')
        basis=HeldPaperObservationJitter(shapes,stats,dict(version='captured_multiscale_material_bias_v2',
            radius_m=.03,probability=1.,frequencies=[1,2,4]))
        self.n,self.paper,self.grasp,self.basis=basis.n,basis.paper,basis.grasp,basis.basis
        self.stats=stats

    def __call__(self,observations,actions):
        s=self.stats;g=slice(self.grasp,self.grasp+4)
        capture=observations[...,g]*s['obs_std'][g]+s['obs_mean'][g]
        eligible=(capture[...,::2]>.5).any(-1).all(1)
        choice=torch.rand(len(observations),device=observations.device)
        drop=eligible&(choice<self.dropout)
        noisy=eligible&(choice>=self.dropout)&(choice<self.dropout+self.probability)
        coefficients=torch.randn(len(observations),self.basis.shape[1],3,device=observations.device)
        bias=torch.einsum('nk,bkc->bnc',self.basis,coefficients)
        bias/=bias.norm(dim=-1).amax(-1,keepdim=True).clamp_min(1e-9)[...,None]
        bias*=((.5+.5*torch.rand(len(observations),device=observations.device))*self.radius*noisy)[:,None,None]
        result=observations.clone();sl=slice(self.paper,self.paper+8*self.n)
        points=result[...,sl].reshape(*result.shape[:2],self.n,8)
        mean=s['obs_mean'][sl].reshape(self.n,8)[:,3:6]
        std=s['obs_std'][sl].reshape(self.n,8)[:,3:6]
        velocity=points[...,3:6]+bias[:,None]/std
        points[...,3:6]=torch.where(drop[:,None,None,None],-mean/std,velocity)
        return result,actions


class FreeHandTranslationJitter:
    """Translate an open, unattached hand coherently and preserve future targets.

    This is a local feedback regularizer, not a claim that a perturbed transition
    was executed in physics. All future absolute command waypoints stay fixed;
    only the first incremental label changes to return toward those waypoints.
    """
    def __init__(self, shapes, stats, radius_m, probability=.5, action_representation='delta_command',
                 stationary_radius_m=0.,stationary_rotation_degrees=0.):
        if shapes.get('hands')!=824 or shapes.get('control_targets')!=76 or shapes.get('grasp_assist')!=4:
            raise ValueError('Expected the registered dual Sharpa observation layout')
        if not 0<radius_m<=.003 or not 0<=probability<=1:
            raise ValueError('Recovery perturbation must be at most 3 mm, with a valid probability')
        if action_representation not in ('absolute','delta_command'):
            raise ValueError('Unknown command representation')
        self.relative=action_representation=='delta_command'
        if not 0<=stationary_radius_m<=.1 or not 0<=stationary_rotation_degrees<=15:
            raise ValueError('Stationary free-hand recovery is bounded by10cm/15degrees')
        if self.relative and (stationary_radius_m or stationary_rotation_degrees):
            raise ValueError('Broad stationary pose augmentation requires absolute waypoint labels')
        self.stationary_radius=float(stationary_radius_m)
        self.stationary_rotation=float(stationary_rotation_degrees)*torch.pi/180
        offsets={};offset=0
        for key,size in sorted(shapes.items()):offsets[key]=offset;offset+=size
        self.stats,self.radius,self.probability=stats,float(radius_m),float(probability)
        self.indices=[]
        device=stats['obs_mean'].device
        for side in range(2):
            command=38*side+torch.tensor([3,7,11],device=device)
            hands=offsets['hands']+16*(23*side+torch.arange(23,device=device))[:,None]+torch.tensor([3,7,11],device=device)
            self.indices.append(dict(action=command,control=offsets['control_targets']+command,
                bodies=hands.flatten(),grasp=offsets['grasp_assist']+2*side,
                poses=offsets['hands']+torch.arange(368*side,368*(side+1),device=device),
                wrist=offsets['control_targets']+38*side+torch.arange(16,device=device),
                joints=offsets['control_targets']+38*side+torch.arange(16,38,device=device)))

    def __call__(self, observations, actions):
        obs=observations.clone();target=actions.clone();s=self.stats
        for idx in self.indices:
            grasp=observations[...,idx['grasp']]*s['obs_std'][idx['grasp']]+s['obs_mean'][idx['grasp']]
            joints=observations[...,idx['joints']]*s['obs_std'][idx['joints']]+s['obs_mean'][idx['joints']]
            eligible=(grasp.abs()<.01).all(1)&(joints.abs()<.12).all(dim=(1,2))
            eligible&=(observations[...,idx['control']].abs()<9.8).all(dim=(1,2))
            eligible&=(observations[...,idx['bodies']].abs()<9.8).all(dim=(1,2))
            # Keep augmented targets inside the normalized diffusion range.
            if self.relative:
                eligible&=(actions[:,0,idx['action']].abs()<.9).all(1)
            eligible&=torch.rand(len(obs),device=obs.device)<self.probability
            # Broad recovery is restricted to free, open hands whose commanded
            # wrist has been stationary over the observed history. This covers
            # goal-boundary states without perturbing captured folding motions.
            position=observations[...,idx['control']]*s['obs_std'][idx['control']]+s['obs_mean'][idx['control']]
            stationary=(position-position[:,-1:]).norm(dim=-1).amax(1)<=.001
            broad=eligible&stationary
            if self.stationary_rotation:
                axis=torch.randn((len(obs),3),device=obs.device)
                axis/=axis.norm(dim=-1,keepdim=True).clamp_min(1e-9)
                angle=torch.rand(len(obs),device=obs.device)*self.stationary_rotation*broad
                skew=obs.new_zeros((len(obs),3,3))
                skew[:,0,1]=-axis[:,2];skew[:,0,2]=axis[:,1]
                skew[:,1,0]=axis[:,2];skew[:,1,2]=-axis[:,0]
                skew[:,2,0]=-axis[:,1];skew[:,2,1]=axis[:,0]
                rotation=(torch.eye(3,device=obs.device)[None]+angle.sin()[:,None,None]*skew+
                          (1-angle.cos())[:,None,None]*(skew@skew))
                shape=obs.shape[:2]
                poses=(obs[...,idx['poses']]*s['obs_std'][idx['poses']]+s['obs_mean'][idx['poses']]).reshape(*shape,23,4,4)
                wrist=(obs[...,idx['wrist']]*s['obs_std'][idx['wrist']]+s['obs_mean'][idx['wrist']]).reshape(*shape,4,4)
                center=wrist[...,:3,3].clone()
                poses[...,:3,3]=torch.einsum('bij,btkj->btki',rotation,poses[...,:3,3]-center[:,:,None])+center[:,:,None]
                poses[...,:3,:3]=rotation[:,None,None]@poses[...,:3,:3]
                wrist[...,:3,:3]=rotation[:,None]@wrist[...,:3,:3]
                for key,value in [('poses',poses.flatten(2)),('wrist',wrist.flatten(2))]:
                    normalized=(value-s['obs_mean'][idx[key]])/s['obs_std'][idx[key]]
                    obs[...,idx[key]]=torch.where(broad[:,None,None],normalized,obs[...,idx[key]])
            delta=torch.randn((len(obs),3),device=obs.device)
            delta/=delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            radius=torch.where(broad,self.stationary_radius,self.radius) if self.stationary_radius else self.radius
            if isinstance(radius,torch.Tensor):radius=radius[:,None]
            delta*=torch.rand((len(obs),1),device=obs.device)*radius*eligible[:,None]
            obs[...,idx['control']]+=delta[:,None,:]/s['obs_std'][idx['control']]
            bodies=delta[:,None,:].expand(-1,23,-1).reshape(len(obs),1,69)
            obs[...,idx['bodies']]+=bodies/s['obs_std'][idx['bodies']]
            if self.relative:
                target[:,0,idx['action']]-=delta/s['action_scale'][idx['action']]
        # Do not clamp here: clipping one pose component would break the coherent
        # rigid pose change. Broad optional perturbations are synthetic recovery
        # regularization, not physically executed transitions or demonstrations.
        return obs,target
