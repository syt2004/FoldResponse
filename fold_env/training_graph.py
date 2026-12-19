"""Optional single-GPU replay of the differentiable part of a training update."""
import torch


class AugmentationGraph:
    """Capture once after the training warmup, keep randomness in device kernels."""
    def __init__(self,fn):
        self.fn=fn
        self.calls=0

    def __call__(self,x,y):
        self.calls+=1
        if self.calls<=3:
            return self.fn(x,y)
        if self.calls==4:
            self.x,self.y=x.clone(),y.clone()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                self.result=self.fn(self.x,self.y)
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.result


class TrainingGraph:
    """Inputs are copied every replay. Optimizer, scheduling and EMA stay eager."""
    def __init__(self,model):
        self.model=model
        self.variants={}
        self.warmup={}

    def run(self,key,fn,*inputs):
        self.warmup[key]=self.warmup.get(key,0)+1
        if self.warmup[key]<=3:
            self.model.zero_grad(set_to_none=True)
            loss,parts=fn(*inputs)
            loss.backward()
            return loss,parts
        if key not in self.variants:
            graph=torch.cuda.CUDAGraph()
            static=tuple(t.clone() for t in inputs)
            self.model.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                loss,parts=fn(*static)
                loss.backward()
            grads=[(p,p.grad) for p in self.model.parameters()]
            self.variants[key]=graph,static,loss,parts,grads
        graph,static,loss,parts,grads=self.variants[key]
        for dst,src in zip(static,inputs,strict=True):
            dst.copy_(src)
        for p,grad in grads:
            p.grad=grad
        graph.replay()
        return loss,parts
