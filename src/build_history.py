"""Download comparable Landsat 8 observations and save real common-pixel summary.
Run from project root: python src/build_history.py
"""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import sys
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

ROOT=Path(__file__).resolve().parents[1]

def read_reference(root):
    data={}
    for k in ('lst','ndvi','ndbi'):
        with rasterio.open(root/'data/city'/f'{k}.tif') as src:
            grid=(src.crs,src.transform,src.width,src.height)
            if data and grid!=previous: raise ValueError('Reference rasters not aligned')
            previous=grid
            data[k]=src.read(1,masked=True).astype('float32').filled(np.nan)
    return data,grid

def index(a,b):
    out=np.full(a.shape,np.nan,dtype='float32'); den=a+b
    np.divide(a-b,den,out=out,where=(np.abs(den)>1e-8))
    out[(out < -1)|(out > 1)]=np.nan
    return out

def read_scene(item,grid,reference_mask,sign):
    crs,transform,w,h=grid
    assets={'red':'red','nir':'nir08','swir':'swir16','thermal':'lwir11','qa':'qa_pixel','sat':'qa_radsat'}
    raw={}
    for k,asset in assets.items():
        href=sign(item.assets[asset].href)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_RETRY_DELAY='2'):
            with rasterio.open(href) as src:
                with WarpedVRT(src,crs=crs,transform=transform,width=w,height=h,resampling=Resampling.nearest) as vrt:
                    raw[k]=vrt.read(1)
    valid=reference_mask & ((raw['qa'].astype('uint32') & 191)==0) & (raw['sat']==0)
    for k in ('thermal','red','nir','swir'): valid &= raw[k]>0
    red,nir,swir=[raw[k].astype('float32')*.0000275-.2 for k in ('red','nir','swir')]
    for a in (red,nir,swir): valid &= (a>=0)&(a<=1)
    lst=raw['thermal'].astype('float32')*.00341802+149-273.15
    data={'lst':lst,'ndvi':index(nir,red),'ndbi':index(swir,nir)}
    for a in data.values(): a[~valid]=np.nan
    return data

def jointly_valid(data):
    return np.logical_and.reduce([np.isfinite(data[k]) for k in ('lst','ndvi','ndbi')])

def compare(scenes, reference_mask):
    common=reference_mask.copy()
    for meta,data in scenes: common &= jointly_valid(data)
    count=int(common.sum()); ref_count=int(reference_mask.sum())
    if count==0: raise ValueError('No common valid pixels across selected scenes')
    rows=[]
    for meta,data in scenes:
        valid=jointly_valid(data)&reference_mask
        rows.append({**meta,'validShare':100*int(valid.sum())/ref_count,'count':count,**{k:float(np.mean(data[k][common],dtype=np.float64)) for k in ('lst','ndvi','ndbi')}})
    return sorted(rows,key=lambda r:r['date']),count,100*count/ref_count

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years',nargs='+',type=int,default=[2023,2024,2025]); args=parser.parse_args()
    try:
        from pystac_client import Client
        import planetary_computer as pc
    except ImportError:
        sys.exit('Missing existing STAC dependencies. Activate .venv; pip install pystac-client planetary-computer')
    md=json.loads((ROOT/'data/raw/metadata.json').read_text()); rid=md['image_id']; refdate=date.fromisoformat(str(md['date'])[:10]); match=re.search(r'LC08_L2\w+_(\d{6})_',rid)
    if not match: sys.exit(f'Expected Landsat 8 Level-2 reference product; found {rid}')
    pathrow=match.group(1); ref,grid=read_reference(ROOT); reference_mask=jointly_valid(ref); n=int(reference_mask.sum())
    if n<100: sys.exit('Too few reference pixels')
    crs,tr,w,h=grid; from rasterio.transform import array_bounds
    bbox=transform_bounds(crs,'EPSG:4326',*array_bounds(h,w,tr)); refmeta={'date':refdate.isoformat(),'id':rid,'cloud':md.get('cloud_cover'),'satellite':'Landsat 8'}
    scenes=[(refmeta,ref)]; skipped=[]
    client=Client.open('https://planetarycomputer.microsoft.com/api/stac/v1')
    for year in sorted(set(args.years)):
        if year>=refdate.year: continue
        target=date(year,refdate.month,refdate.day)
        print(f'Searching {year}, same Landsat 8 path/row {pathrow}',flush=True)
        try:
            items=list(client.search(collections=['landsat-c2-l2'],bbox=bbox,datetime=f'{year}-05-01/{year}-06-10',query={'eo:cloud_cover':{'lt':30}},max_items=300).items())
            candidates=[i for i in items if re.search(r'LC08_L2SP_'+pathrow+r'_',i.id) and all(k in i.assets for k in ('red','nir08','swir16','lwir11','qa_pixel','qa_radsat'))]
            candidates.sort(key=lambda i:(abs((i.datetime.date()-target).days),i.properties.get('eo:cloud_cover',100)))
            accepted=False
            for item in candidates:
                try:
                    print('  Reading',item.id,flush=True)
                    data=read_scene(item,grid,reference_mask,pc.sign)
                    cover=int(jointly_valid(data).sum())/n
                    if cover<.80: print(f'  Skipping: {cover:.1%} reference coverage');continue
                    meta={'date':item.datetime.date().isoformat(),'id':item.id,'cloud':item.properties.get('eo:cloud_cover'),'satellite':'Landsat 8'}
                    tentative=scenes+[(meta,data)]
                    _,_,common_share=compare(tentative,reference_mask)
                    if common_share<70: print(f'  Skipping: common coverage {common_share:.1f}%');continue
                    scenes=tentative;accepted=True;break
                except Exception as exc: print(f'  Scene failed: {type(exc).__name__}: {exc}')
            if not accepted: skipped.append(f'{year}: no usable comparable scene (coverage requirements or download failure).')
        except Exception as exc: skipped.append(f'{year}: search failed ({type(exc).__name__}).'); print(exc)
    rows,count,share=compare(scenes,reference_mask)
    output={'referenceId':rid,'rows':rows,'commonCount':count,'commonShare':share,'referenceCount':n,'skipped':skipped,'message':'Selected May–early June Landsat 8 snapshots on identical jointly valid grid cells. Not annual averages or climate trends. Each historical scene must cover >=80% of reference pixels; common coverage >=70%.'}
    out=ROOT/'data/history/comparison.json';out.parent.mkdir(parents=True,exist_ok=True)
    if len(rows)<2:
        print('No historical observation was retrieved. No comparison written; previous file preserved.');sys.exit(1)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(output,indent=2,allow_nan=False));tmp.replace(out)
    print(f'Wrote {out}: {len(rows)} real scenes; {count:,} common pixels ({share:.1f}%).')
    for r in rows: print(r['date'],f"{r['lst']:.2f} C",r['id'])
    for s in skipped: print(s)

if __name__=='__main__': main()
