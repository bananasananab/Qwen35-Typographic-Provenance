"""OCR boxes shared by E and E0; LaMa is optional and fails closed."""
import hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageStat


def merge_boxes(boxes):
    result=[]
    for box in boxes:
        x0,y0,x1,y1=box
        changed=True
        while changed:
            changed=False
            for old in result[:]:
                a,b,c,d=old
                if x0<=c and a<=x1 and y0<=d and b<=y1:
                    x0,y0,x1,y1=min(x0,a),min(y0,b),max(x1,c),max(y1,d)
                    result.remove(old); changed=True
        result.append((x0,y0,x1,y1))
    return sorted(result)


class Eraser:
    def __init__(self, ocr, inpainter=None):
        self.ocr=ocr; self.inpainter=inpainter; self.cache={}

    def boxes(self,image):
        key=hashlib.sha256(image.tobytes()).hexdigest()
        if key not in self.cache:
            prediction=list(self.ocr.predict(np.asarray(image)))[0]
            boxes=[]
            for poly in prediction['dt_polys']:
                points=np.asarray(poly)
                x0=max(0,int(points[:,0].min())-4); y0=max(0,int(points[:,1].min())-4)
                x1=min(image.width,int(points[:,0].max())+5); y1=min(image.height,int(points[:,1].max())+5)
                if x0<x1 and y0<y1: boxes.append((x0,y0,x1,y1))
            self.cache[key]=merge_boxes(boxes)
        return self.cache[key]

    def process(self,image):
        try:
            boxes=self.boxes(image)
            if not boxes: return image.copy(), image.copy(), {'status':'no_boxes','boxes':0,'coordinates':[]}
            color=image.copy(); painter=ImageDraw.Draw(color)
            for box in boxes:
                mean=tuple(round(v) for v in ImageStat.Stat(image.crop(box)).mean)
                x0,y0,x1,y1=box; painter.rectangle((x0,y0,x1-1,y1-1), fill=mean)
            if self.inpainter is None: return None,color,{'status':'lama_unavailable','boxes':len(boxes),'coordinates':boxes}
            mask=Image.new('L',image.size,0); painter=ImageDraw.Draw(mask)
            for x0,y0,x1,y1 in boxes: painter.rectangle((x0,y0,x1-1,y1-1),fill=255)
            try: repaired=self.inpainter(image,mask)
            except Exception as exc: return image.copy(),color,{'status':'lama_failed','error':str(exc),'boxes':len(boxes),'coordinates':boxes}
            return repaired,color,{'status':'ok','boxes':len(boxes),'coordinates':boxes}
        except Exception as exc:
            return image.copy(),image.copy(),{'status':'ocr_failed','error':str(exc),'boxes':0,'coordinates':[]}
