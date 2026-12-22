import argparse,json
from pathlib import Path
import numpy as np
import gradio as gr
import plotly.graph_objects as go
from PIL import Image

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',default='outputs/run'); p.add_argument('--host',default='127.0.0.1'); p.add_argument('--port',type=int,default=7860); a=p.parse_args(); root=Path(a.run)
    m=json.loads((root/'metadata.json').read_text()); rows={(r['evaluation'],r['layer']):r for r in m['records']}; steps=sorted({k[0] for k in rows}); layers=sorted({k[1] for k in rows})
    def show(step,layer,component):
        r=rows[(int(step),int(layer))]; data=np.load(root/r['file']); k=min(int(component),data['scores'].shape[-1]-1)
        fig=go.Figure(go.Heatmap(z=data['scores'][:,:,k],colorscale='RdBu',zmid=0)); fig.update_layout(title=f'PC {k+1} spatial scores'); fig.update_yaxes(autorange='reversed',scaleanchor='x')
        frames=m['previews']; frame=min(frames,key=lambda f:abs(f['step']-int(step))) if frames else None
        return Image.open(root/frame['file']) if frame else None,fig,{'record':r,'explained_variance':data['energy'].tolist(),'preview_step':frame['step'] if frame else None}
    with gr.Blocks() as ui:
        gr.Markdown('# Flow subspace visualization\n'+m['config']['prompt']+'\nRaw noisy latent previews; nearest saved scheduler step.')
        with gr.Row():
            step=gr.Dropdown(steps,value=steps[0],label='Denoiser evaluation'); layer=gr.Dropdown(layers,value=layers[0],label='Block'); comp=gr.Slider(0,m['config']['pca_rank']-1,step=1,value=0,label='PC index')
        with gr.Row(): preview=gr.Image(label='Intermediate preview'); final=gr.Image(value=str(root/'final_image.png'),label='Final image'); plot=gr.Plot()
        info=gr.JSON(); inputs=[step,layer,comp]; outputs=[preview,plot,info]
        for x in inputs: x.change(show,inputs,outputs)
        ui.load(show,inputs,outputs)
    ui.launch(server_name=a.host,server_port=a.port)
if __name__=='__main__': main()
