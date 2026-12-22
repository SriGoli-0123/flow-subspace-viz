import argparse,json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

def main():
    p=argparse.ArgumentParser(); p.add_argument('run'); a=p.parse_args(); root=Path(a.run)
    m=json.loads((root/'metadata.json').read_text()); rows=m['records']; layers=sorted({r['layer'] for r in rows}); steps=sorted({r['evaluation'] for r in rows})
    grid=np.full((len(layers),len(steps)),np.nan)
    for r in rows:
        if r['distance'] is not None: grid[layers.index(r['layer']),steps.index(r['evaluation'])]=r['distance']
    fig=go.Figure(go.Heatmap(z=grid,x=steps,y=layers,colorbar=dict(title='Radians'))); fig.update_layout(title='Consecutive Grassmann distances',xaxis_title='Denoiser evaluation',yaxis_title='Transformer block'); fig.write_html(root/'geodesic_heatmap.html')
    fig=go.Figure(); first=rows[0]
    for r in rows:
        z=np.load(root/r['file'])['scores'][:,:,0]; fig.add_trace(go.Heatmap(z=z,visible=r is first,colorscale='RdBu',zmid=0))
    fig.update_layout(title='Dynamic PCA: first component spatial score',sliders=[dict(steps=[dict(label=f"E{r['evaluation']} L{r['layer']}",method='update',args=[{'visible':[i==j for j in range(len(rows))]}]) for i,r in enumerate(rows)])]); fig.write_html(root/'activations.html')
    if m['previews']:
        with imageio.get_writer(root/'generation.mp4',fps=5) as w:
            for f in m['previews']: w.append_data(imageio.imread(root/f['file']))
    np.savez(root/'metrics.npz',distance=grid,layers=layers,evaluations=steps)
if __name__=='__main__': main()
