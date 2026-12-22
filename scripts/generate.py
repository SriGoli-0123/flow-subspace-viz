import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from diffusers import SanaPipeline
from src.geometry import pca, distance

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prompt', required=True); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=30); p.add_argument('--pca-rank',type=int,default=16)
    p.add_argument('--size',type=int,default=512); p.add_argument('--guidance',type=float,default=4.5)
    p.add_argument('--model',default='Efficient-Large-Model/Sana_1600M_512px_diffusers')
    p.add_argument('--output',default='outputs/run'); p.add_argument('--preview-every',type=int,default=1)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    if min(a.steps,a.pca_rank,a.preview_every)<1: raise ValueError('Positive steps, rank and preview interval required')
    pipe=SanaPipeline.from_pretrained(a.model,torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=False)
    records=[]; previous={}; previews=[]; handles=[]; current={'eval':-1,'timestep':None}
    def pre(module,args,kwargs):
        current['eval']+=1
        t=kwargs.get('timestep'); current['timestep']=float(t.flatten()[0]) if t is not None else None
    handles.append(pipe.transformer.register_forward_pre_hook(pre,with_kwargs=True))
    def hook(layer):
        def capture(module,args,result):
            h=result[0] if isinstance(result,(tuple,list)) else result
            if not isinstance(h,torch.Tensor) or h.ndim!=3: raise RuntimeError(f'Unexpected block output {type(h)}')
            # Diffusers CFG concatenates unconditional then conditional batches.
            h=h[-1].detach(); n=h.shape[0]; side=math.isqrt(n)
            if side*side!=n: raise RuntimeError(f'Expected square token grid, got {n}')
            # Isolate PCA RNG from generation RNG.
            with torch.random.fork_rng(devices=[h.device]):
                torch.manual_seed(a.seed+layer+1009*current['eval']); v,z,energy=pca(h,a.pca_rank)
            v=v.cpu(); z=z.cpu(); energy=energy.cpu()
            old=previous.get(layer); d=None if old is None else distance(old,v)
            if old is not None:
                signs=torch.where((old*v).sum(0)<0,-1.,1.); v=v*signs; z=z*signs
            previous[layer]=v
            name=f"eval_{current['eval']:03d}_layer_{layer:03d}.npz"
            np.savez_compressed(out/name,basis=v.numpy(),scores=z.numpy().reshape(side,side,-1),energy=energy.numpy())
            records.append(dict(evaluation=current['eval'],layer=layer,timestep=current['timestep'],distance=d,file=name))
        return capture
    for i,block in enumerate(pipe.transformer.transformer_blocks): handles.append(block.register_forward_hook(hook(i)))
    def callback(pipeline,i,t,kw):
        if i%a.preview_every==0 or i==a.steps-1:
            previews.append((i,kw['latents'].detach().cpu()))
        return kw
    try:
        with torch.inference_mode():
            result=pipe(prompt=a.prompt,height=a.size,width=a.size,num_inference_steps=a.steps,guidance_scale=a.guidance,generator=torch.Generator(device='cuda').manual_seed(a.seed),callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'])
            result.images[0].save(out/'final_image.png')
    finally:
        for h in handles: h.remove()
    # Decode after generation, avoiding interference with the denoising loop.
    frames=[]
    with torch.inference_mode():
        for i,latent in previews:
            latent=latent.to(device=pipe.vae.device,dtype=pipe.vae.dtype)
            latent=latent/pipe.vae.config.scaling_factor
            shift=getattr(pipe.vae.config,'shift_factor',None)
            if shift is not None: latent=latent+shift
            image=pipe.vae.decode(latent,return_dict=False)[0]
            image=pipe.image_processor.postprocess(image,output_type='pil')[0]
            name=f'preview_{i:03d}.png'; image.save(out/name); frames.append(dict(step=i,file=name))
    (out/'metadata.json').write_text(json.dumps(dict(config=vars(a),records=records,previews=frames,peak_gpu_bytes=torch.cuda.max_memory_allocated()),indent=2))
    print(f'Saved {len(records)} activation records to {out}')
if __name__=='__main__': main()
