"""Optional replay of the frozen DDIM arithmetic. No changes to plans or controls."""
import torch


class FrozenSampler:
    """Capture only deterministic denoising. New states and new noise every plan."""
    def __init__(self,model,x,cond,active):
        if model.training or x.device.type!='cuda' or not model.wrist_anchor_residual or (
                model.config['prediction_type']!='sample' or active is None):
            raise ValueError('Expected a frozen CUDA wrist-relative DDIM sampler')
        self.graph=torch.cuda.CUDAGraph()
        self.x=x.clone()
        self.cond=cond.clone()
        self.active=active.clone()
        scheduler=model.sampler
        t=scheduler.timesteps
        self.steps=t.clone()
        self.alpha=scheduler.alphas_cumprod.to(x.device)
        times=t.tolist()
        def denoise():
            y=self.x
            for j,k in enumerate(times):
                y=torch.where(self.active,y,self.x*(1-self.alpha[k]).sqrt())
                clean=model.unet(y,self.steps[j],global_cond=self.cond)
                y=scheduler.step(clean,k,y,eta=0.0).prev_sample
            return y
        stream=torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                denoise()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph,stream=stream):
            self.output=denoise()

    def __call__(self,x,cond,active):
        self.x.copy_(x)
        self.cond.copy_(cond)
        self.active.copy_(active)
        self.graph.replay()
        return self.output.clone()
