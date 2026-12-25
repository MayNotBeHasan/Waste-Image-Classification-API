"""A single-head scaled dot-product self-attention layer."""
import torch
from torch import nn
import math


class SelfAttention(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.dimension=dimension
        self.query=nn.Linear(dimension,dimension,bias=False)
        self.key=nn.Linear(dimension,dimension,bias=False)
        self.value=nn.Linear(dimension,dimension,bias=False)
        self.output=nn.Linear(dimension,dimension,bias=False)

    def forward(self,x,causal=False):
        q,k,v=self.query(x),self.key(x),self.value(x)
        scores=q@k.transpose(-2,-1)/math.sqrt(self.dimension)
        if causal:
            mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool,device=x.device).triu(1)
            scores=scores.masked_fill(mask,float("-inf"))
        weights=scores.softmax(dim=-1)
        return self.output(weights@v),weights


def demo():
    import json
    from .data import ART
    torch.manual_seed(42)
    layer=SelfAttention(16)
    x=torch.randn(2,5,16,requires_grad=True)
    y,weights=layer(x,causal=True)
    y.square().mean().backward()
    assert torch.allclose(weights.sum(-1),torch.ones(2,5))
    assert torch.count_nonzero(weights.triu(1))==0
    ART.mkdir(exist_ok=True)
    result={"input_shape":list(x.shape),"output_shape":list(y.shape),
            "weight_shape":list(weights.shape),"causal_weights":weights[0].detach().tolist(),
            "gradient_norm":float(x.grad.norm())}
    (ART/"attention-demo.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)

if __name__=="__main__":
    demo()
