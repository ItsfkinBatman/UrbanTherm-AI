"""Data-backed additions to Amber dashboard; no generated measurements."""
import base64
import json
from pathlib import Path
import numpy as np
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping

# Representative reference points, not neighbourhood polygons or averages.
LOCALITIES = [
    ('MP Nagar / Maharana Pratap Nagar',23.23428,77.43457,'https://www.geocords.com/place/no-10-near-manohar-dairy-mp-nagar-zone-i-zone-i-maharana-pratap-nagar-bhopal-madhya-pradesh-462011-india-196054/'),
    ('New Market / TT Nagar',23.235282,77.400898,'https://www.tcil.net.in/tender/pdf/24f2219_2.pdf'),
    ('Arera Colony',23.21118,77.432905,'https://en.wikipedia.org/wiki/Arera_Colony'),
    ('Kolar Road / Sarvadharam Colony',23.1882491,77.4171539,'https://www.sanchibhopal.com/CMS/PageImgDoc/9cd38c41-88f4-4230-b721-5b242efa9a43-Bhopal%20City%20Parlour%20Avantan%20Form.pdf'),
] + [(name,lat,lon,'https://geographic.org/streetview/india/madhya_pradesh/bhopal/bhopal.html') for name,lat,lon in [
    ('Bairagarh / Sant Hirdaram Nagar',23.26526,77.345853),('Anand Nagar',23.243348,77.473282),('Govindpura',23.24937,77.435832),('Jahangirabad',23.244185,77.409435),('Shivaji Nagar',23.226655,77.429243),('Trilanga',23.194084,77.438643),('Arera Hills',23.238478,77.430216),('Misrod',23.16674,77.463719),('Subhash Nagar',23.252568,77.426603),('AIIMS Bhopal',23.208455,77.46048),('RGPV',23.305872,77.358104),('Ayodhya Nagar',23.272949,77.473065),('Bag Mungalia',23.191465,77.478801)]]

def ward_path(root):
    for name in ('bhopal_wards_clean.geojson','bhopal_wards.geojson'):
        p=Path(root)/'data/boundary'/name
        if p.exists(): return p
    return None

def mean(a, mask):
    x=a[mask & np.isfinite(a)]
    return float(x.mean(dtype=np.float64)) if x.size else None

def ward_analysis(root, arrays, transform, crs):
    path=ward_path(root)
    if not path: return {'rows':[], 'geojson':None, 'note':'Ward boundary file not found. Restore data/boundary/bhopal_wards_clean.geojson.'}
    raw=json.loads(path.read_text(encoding='utf-8'))
    source_crs=raw.get('crs',{}).get('properties',{}).get('name','EPSG:4326')
    rows=[]; features=[]; skipped=0
    for idx,f in enumerate(raw.get('features',[])):
        try:
            geom=shape(f['geometry'])
            if not geom.is_valid:
                try:
                    from shapely import make_valid
                except ImportError:
                    from shapely.validation import make_valid
                geom=make_valid(geom)
            if geom.is_empty: raise ValueError('empty geometry')
            if geom.geom_type=='GeometryCollection':
                from shapely.ops import unary_union
                geom=unary_union([g for g in geom.geoms if g.geom_type in ('Polygon','MultiPolygon')])
            if geom.geom_type not in ('Polygon','MultiPolygon') or geom.is_empty: raise ValueError('not a polygon')
            native=transform_geom(source_crs,crs,mapping(geom))
            mask=geometry_mask([native],out_shape=arrays['lst'].shape,transform=transform,invert=True)
            joint=mask & np.isfinite(arrays['priority']); count=int(joint.sum()); total=int(mask.sum()); n=int((joint & (arrays['priority']==4)).sum())
            props={''.join(c for c in str(k).lower() if c.isalnum()):v for k,v in (f.get('properties') or {}).items()}
            number=next((props[k] for k in ('wardno','wardnum','wardnumber','wardid','ward','wardcode','wardnumbe') if k in props and props[k] is not None and str(props[k]).strip()),None)
            name=next((props[k] for k in ('wardname','name','title') if k in props and props[k] is not None and str(props[k]).strip()),None)
            label=(str(number) if str(number).lower().startswith('ward') else 'Ward '+str(number)) if number is not None else str(name) if name is not None else f'Boundary feature {idx+1}'
            if number is not None and name is not None and str(name).lower() not in (label.lower(),str(number).lower()): label+=' · '+str(name)
            uid=str(idx+1); coverage=100*count/total if total else 0
            rows.append({'id':uid,'name':label,'count':count,'total':total,'coverage':coverage,'eligible':count>=100 and coverage>=50,'priorityCount':n,'share':100*n/count if count else None,'lst':mean(arrays['lst'],joint),'ndvi':mean(arrays['ndvi'],joint),'ndbi':mean(arrays['ndbi'],joint)})
            features.append({'type':'Feature','properties':{'id':uid,'name':label},'geometry':transform_geom(source_crs,'EPSG:4326',mapping(geom.simplify(0.00001 if source_crs=='EPSG:4326' else 0,preserve_topology=True)))})
        except Exception as exc:
            skipped+=1
            print(f'Ward feature {idx+1} skipped: {exc}')
    rows.sort(key=lambda r:(not r['eligible'],-(r['share'] if r['share'] is not None else -1),-r['priorityCount'],r['name']))
    rank=0
    for r in rows:
        if r['eligible']: rank+=1; r['rank']=rank
        else: r['rank']=None
    return {'rows':rows,'geojson':{'type':'FeatureCollection','features':features},'note':f'{len(rows)} boundary features analysed; {skipped} skipped. Historical DataMeet boundaries; not verified against latest official wards. Rank by priority share, with >=100 jointly valid pixels and >=50% polygon-grid coverage. Water and missing data reduce coverage. Overlaps may exist.'}

def pack_grid(dest_arrays, transform, w, h):
    # nearest-resampled values from the same grid used by map image overlays
    result={'width':w,'height':h,'transform':[transform.a,transform.c,transform.e,transform.f],'bands':{}}
    for k,scale in [('lst',100),('ndvi',10000),('ndbi',10000),('priority',1),('hotspots',1)]:
        a=dest_arrays[k]; good=np.isfinite(a); out=np.full(a.shape,-32768,dtype='<i2')
        out[good]=np.clip(np.rint(a[good]*scale),-32767,32767).astype('<i2')
        result['bands'][k]={'scale':scale,'data':base64.b64encode(out.tobytes()).decode('ascii')}
    return result

def history_payload(root, metadata):
    p=Path(root)/'data/history/comparison.json'
    if not p.exists(): return {'rows':[],'message':'Historical scenes have not been prepared. Run python src/build_history.py in the project terminal.'}
    try:
        x=json.loads(p.read_text())
        if x.get('referenceId')!=metadata['id']: raise ValueError('Reference scene changed; rebuild historical comparison.')
        return x
    except Exception as exc: return {'rows':[],'message':f'Historical data unavailable: {exc}'}
