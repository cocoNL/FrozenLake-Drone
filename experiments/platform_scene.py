"""Generate original FrozenLake grids for PhantasyIsland custom-scene import."""
from pathlib import Path
import json
from lake import MAPS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'platform'
OUT.mkdir(exist_ok=True)


def make_scene(grid, cell_m, origin_m, weights=None):
    tags=[]
    barriers=[]
    width=len(grid[0])
    for r,row in enumerate(grid):
        for c,tile in enumerate(row):
            state=r*width+c
            x=origin_m+r*cell_m
            y=origin_m+c*cell_m
            color={'S':'#22C9DE','F':'#C6E8F4','H':'#D64955','G':'#33B875'}[tile]
            if tile=='F' and weights is not None and weights[state]>1:
                color='#E8AB59' if weights[state]>=5 else '#F4DEA2'
            tags.append(dict(tag=f'{state:02d} {tile}',w=cell_m*.84,l=cell_m*.84,d=.01,color=color,
                             x=x,y=y,h=.01,rY=0,rX=90,rZ=0))
            # The thin colored frames are visible ground markers, not collision meshes.
            barriers.append(dict(comment=f'cell-{state}',type='template',
                                 template={'type':'RectanglePipePanel','rectanglePipePanel':{'x':cell_m*10*.92,'y':cell_m*10*.92,'radius':.05,'radialSegments':8}},
                                 x=x,y=y,h=.025,rX=90,rY=0,rZ=0,color=color,noPhysics=True))
    return dict(version={'levelsAlgorithm':3}, area={'H':4,'X':6,'Y':6},globalOffset={'X':3,'Y':3},
                areaMapPath='assets/textures/6x6.jpg',barrierLibPath='assets/module/area_1.glb',barrierOffset={'X':0,'Y':0},
                barriers=barriers,levelsAlgorithm={'timeline':{}},levels=[],levelsTable=[],levelsCodeJS='',
                tagsOffset={'X':0,'Y':0},tags=tags,airplaneOffset={'X':0,'Y':0},
                airplanes=[dict(typeName='FH0A',addr='COM5',x=origin_m,y=origin_m,h=0,rY=-90,rX=0,rZ=0)],
                takeoffArea={'x':[origin_m-.2,origin_m+.2],'y':[origin_m-.2,origin_m+.2],'h':[0,0]})


def main():
    for name,grid,cell,origin in [('冰湖4x4',MAPS['4x4'],1.,1.),('冰湖8x8',MAPS['8x8'],.6,.8)]:
        (OUT/f'{name}.json').write_text(json.dumps(make_scene(grid,cell,origin),indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':main()
