import math
import torch
from src.geometry import pca,distance

def test_distance():
    a=torch.eye(4)[:,:2]; b=torch.eye(4)[:,2:]
    assert distance(a,a)<1e-6
    assert abs(distance(a,b)-math.pi/2*math.sqrt(2))<1e-6
    assert distance(a,a.flip(1))<1e-6

def test_pca():
    v,z,e=pca(torch.randn(40,20),4)
    assert v.shape==(20,4) and z.shape==(40,4)
    assert torch.allclose(v.T@v,torch.eye(4),atol=1e-5)
    assert e.sum()<=1.00001
