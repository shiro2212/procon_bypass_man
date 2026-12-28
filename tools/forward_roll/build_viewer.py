"""Build an offline comparison document from the same timeline the Pi reads."""
import argparse
import json
from pathlib import Path

here=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('--patterns',type=Path,default=here.parents[1]/'examples/zl_sneak/roll_patterns.json')
cli.add_argument('--out',type=Path,default=Path('PBM_Forward_Roll_Lab.html'))
args=cli.parse_args()
data=json.loads(args.patterns.read_text(encoding='utf-8'))
assert data['fps']==60 and data['version']==1
for tag in ['instant','short','perpendicular','fixed','previous']:
    assert tag in data['patterns']
template=(here/'viewer.template.html').read_text(encoding='utf-8')
assert template.count('__PATTERNS__')==1
payload=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
args.out.write_text(template.replace('__PATTERNS__',payload),encoding='utf-8')
print(len(data['patterns']),args.out)
