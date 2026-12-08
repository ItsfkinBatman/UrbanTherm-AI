from pathlib import Path
import base64
import io
import json
import csv
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, transform_bounds, Resampling
from rasterio.transform import array_bounds
from PIL import Image
import matplotlib as mpl
import streamlit as st
from urbantherm_extensions import ward_analysis, ward_path, pack_grid, history_payload, LOCALITIES

ROOT = Path(__file__).resolve().parent
ZONE_COLORS = ['#40a98b', '#dfcb70', '#eb954b', '#d64c46']
HEAT = ['Low heat', 'Moderate heat', 'High heat', 'Very high heat']
PRIORITY = ['Lower priority', 'Vegetation priority', 'Heat priority', 'Highest priority']


def build_payload(root):
    root = Path(root)
    arrays = {}
    grid = None
    for name in ['lst','ndvi','ndbi','hotspots']:
        with rasterio.open(root/'data/city'/f'{name}.tif') as src:
            current = (src.shape, src.crs, src.transform)
            if grid is not None and current != grid:
                raise ValueError(f'Raster alignment mismatch: {name}')
            grid = current
            arrays[name] = src.read(1, masked=True).astype('float32').filled(np.nan)
    lst, ndvi, ndbi, hotspots = (arrays[k] for k in ['lst','ndvi','ndbi','hotspots'])
    valid = np.isfinite(lst)
    joint = valid & np.isfinite(ndvi) & np.isfinite(ndbi)
    if not valid.any() or joint.sum() < 2:
        raise ValueError('Not enough valid satellite observations.')
    q = np.percentile(lst[valid], [25,50,75])
    veg_threshold = float(np.percentile(ndvi[joint],25))
    priority = np.full(lst.shape,np.nan,dtype='float32')
    priority[joint] = 1
    priority[joint & (ndvi <= veg_threshold)] = 2
    priority[joint & (lst > q[2])] = 3
    priority[joint & (lst > q[2]) & (ndvi <= veg_threshold)] = 4
    arrays['priority'] = priority
    critical = priority == 4
    with rasterio.open(root/'data/city/lst.tif') as src:
        dst, w, h = calculate_default_transform(src.crs,'EPSG:3857',src.width,src.height,*src.bounds)
        bounds = transform_bounds('EPSG:3857','EPSG:4326',*array_bounds(h,w,dst))
        west,south,east,north = bounds
        layers = {}
        dest_arrays = {}
        for key,cmap,label in [('lst','inferno','Surface temperature'),('ndvi','BrBG','Vegetation index'),('ndbi','PuOr_r','Built-up index'),('hotspots',None,'Relative heat zones'),('priority',None,'Cooling priority')]:
            data = arrays[key]
            dest = np.full((h,w),np.nan,dtype='float32')
            reproject(data,dest,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=dst,dst_crs='EPSG:3857',dst_nodata=np.nan,resampling=Resampling.nearest)
            dest_arrays[key] = dest
            cat = cmap is None
            if cat:
                colors = mpl.colors.ListedColormap(ZONE_COLORS); lo,hi = .5,4.5
            else:
                colors = mpl.colormaps[cmap]
                lo,hi = (float(np.nanmin(data)),float(np.nanmax(data))) if key=='lst' else (-1,1)
                if lo==hi: hi=lo+1e-6
            rgba = colors(mpl.colors.Normalize(lo,hi,clip=True)(dest))
            rgba[~np.isfinite(dest)] = 0
            buf=io.BytesIO(); Image.fromarray((rgba*255).astype('uint8')).save(buf,format='PNG',optimize=True)
            layers[key]={'image':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),'lo':lo,'hi':hi,'label':label,'colors':ZONE_COLORS if cat else [mpl.colors.to_hex(colors(x)) for x in np.linspace(0,1,9)]}
    def stats(a):
        return {'min':float(np.nanmin(a)), 'mean':float(np.nanmean(a)), 'max':float(np.nanmax(a)), 'count':int(np.isfinite(a).sum())}
    def dist(a,labels):
        n=int(np.isfinite(a).sum())
        return [{'name':label,'count':int((a==i).sum()),'share':float((a==i).sum()/n*100)} for i,label in enumerate(labels,1)]
    frame=np.column_stack([lst[joint],ndvi[joint],ndbi[joint]])
    corr=np.corrcoef(frame,rowvar=False)
    corr=[[float(x) if np.isfinite(x) else None for x in row] for row in corr]
    sample=frame[np.random.default_rng(42).choice(len(frame),min(5000,len(frame)),replace=False)]
    counts,edges=np.histogram(lst[valid],bins=30)
    md=json.loads((root/'data/raw/metadata.json').read_text())
    pr=dist(priority,PRIORITY)
    boundary_path=root/'data/boundary/bhopal_city.geojson'
    boundary=json.loads(boundary_path.read_text()) if boundary_path.exists() else None
    metadata={'satellite':str(md.get('satellite','Landsat')).replace('-',' ').title(),'date':str(md.get('date','Unknown'))[:10],'cloud':md.get('cloud_cover','Unknown'),'id':str(md.get('image_id','Unknown'))}
    return {'wards':ward_analysis(root, arrays, grid[2], grid[1]),'lookup':pack_grid(dest_arrays,dst,w,h),'localities':LOCALITIES,'history':history_payload(root, metadata),'boundary':boundary,'layers':layers,'bounds':[[south,west],[north,east]],'stats':{k:stats(arrays[k]) for k in ['lst','ndvi','ndbi']},'q':q.tolist(),'vegThreshold':veg_threshold,'heat':dist(hotspots,HEAT),'priority':pr,'critical':{'count':int(critical.sum()),'share':pr[3]['share'],'temp':float(np.mean(lst[critical])) if critical.any() else None,'ndvi':float(np.mean(ndvi[critical])) if critical.any() else None,'ndbi':float(np.mean(ndbi[critical])) if critical.any() else None},'joint':int(joint.sum()),'corr':corr,'sample':np.round(sample,4).tolist(),'hist':{'counts':counts.tolist(),'edges':edges.tolist()},'metadata':{'satellite':str(md.get('satellite','Landsat')).replace('-',' ').title(),'date':str(md.get('date','Unknown'))[:10],'cloud':md.get('cloud_cover','Unknown'),'id':str(md.get('image_id','Unknown'))}}


def render_html(payload, template):
    return template.replace('__PAYLOAD__',json.dumps(payload,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026'))


def main():
    st.set_page_config(page_title='UrbanTherm AI | Spatial Intelligence',layout='wide',initial_sidebar_state='collapsed')
    st.markdown('''<style>.block-container{padding:0!important;max-width:none!important} [data-testid="stHeader"]{display:none!important} [data-testid="stAppViewContainer"]{background:#06131d} [data-testid="stVerticalBlock"]{gap:0!important} iframe[title="UrbanTherm dashboard"],iframe[title="st.iframe"],iframe[title="streamlit.components.v1.html"]{height:100dvh!important;border:0!important;display:block!important} </style>''',unsafe_allow_html=True)
    # Cache against file changes; arguments are serializable strings/numbers only.
    paths=[ROOT/'data/city'/f'{k}.tif' for k in ['lst','ndvi','ndbi','hotspots']]+[ROOT/'data/raw/metadata.json']
    boundary_path=ROOT/'data/boundary/bhopal_city.geojson'
    if boundary_path.exists(): paths.append(boundary_path)
    for extra in [ward_path(ROOT), ROOT/'data/history/comparison.json', ROOT/'urbantherm_extensions.py']:
        if extra is not None and extra.exists(): paths.append(extra)
    @st.cache_data(show_spinner=False)
    def load(root, fingerprint):
        return build_payload(root)
    try:
        payload=load(str(ROOT),tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in paths))
        page=render_html(payload,(ROOT/'urbantherm_ui.html').read_text(encoding='utf-8'))
    except Exception as exc:
        st.error(f'Unable to load UrbanTherm dataset or interface: {exc}')
        st.stop()
    if hasattr(st,'iframe'):
        st.iframe(page,height=900,alt='UrbanTherm dashboard')
    else:
        from streamlit.components.v1 import html
        html(page,height=900,scrolling=True)

if __name__=='__main__':
    main()
