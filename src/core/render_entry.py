"""Run an approved renderer with Windows-reference Pillow BASIC layout."""
import argparse,runpy,sys
from pathlib import Path
from PIL import ImageFont

POLICY='Pillow.ImageFont.Layout.BASIC'
TARGETS={'full_checks.py','cpu_checks.py','train.py','score.py','replay.py','score_test.py','c_migration_check.py','aux_run.py','erase_guard.py'}

class RenderFont:
    def __getattr__(self,name): return getattr(ImageFont,name)
    def truetype(self,font,size=10,index=0,encoding='',layout_engine=None):
        return ImageFont.truetype(font,size=size,index=index,encoding=encoding,layout_engine=ImageFont.Layout.BASIC if layout_engine is None else layout_engine)

def activate():
    import render_views
    proxy=RenderFont()
    render_views.r.ImageFont=proxy
    return proxy

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('target',choices=sorted(TARGETS));p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    proxy=activate(); target=Path(__file__).resolve().parent/a.target
    sys.argv=[str(target),*a.args]
    if a.target=='full_checks.py':
        import full_checks
        full_checks.ImageFont=proxy
        full_checks.main()
    else:runpy.run_path(str(target),run_name='__main__')
if __name__=='__main__':main()
