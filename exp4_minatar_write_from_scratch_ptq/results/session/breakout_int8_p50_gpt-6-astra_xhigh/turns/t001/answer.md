```python
import numpy as np, json
np.savez('original.npz', **{n:load(n) for n in NAMES})
open('notes.md','w').write('Goal: analytic quantized policy design; no network eval/simulation in sandbox. Original saved original.npz. Direction units 4/5 encode dx/dy, preserved initially. Baseline uses two-cell landing interval when descending, center [4,5] when ascending. h1 encodes twice(midpoint-paddle); h2 gates direction and tanh magnitude > .949; no-op inside interval. Tools total 50 passes required.\n')
code = '''
import numpy as np
def fold(z):
    z = z % 20
    return z if z < 10 else 19-z
def build(up="center"):
    orig=np.load("original.npz")
    q={n:np.zeros(SHAPES[n],dtype=np.int64) for n in NAMES}
    q["W1"][:,4:6]=orig["W1"][:,4:6]
    q["b1"][5]=127
    for j in range(4):
        dx=1 if j%2==0 else -1
        for c in range(10):
            q["W1"][inp(9,c,0),j]=-2*c
        for r in range(10):
            for c in range(10):
                if j<2:
                    a=fold(c+dx*(8-r)); b=fold(c+dx*(9-r))
                elif up=="center":
                    a,b=4,5
                elif up=="brick3":
                    a=fold(c+dx*(r+1)); b=fold(c+dx*(r+2))
                elif up=="top":
                    a=fold(c+dx*(r+9)); b=fold(c+dx*(r+10))
                q["W1"][inp(r,c,3),j]=a+b
        for side in range(2):
            k=2*j+side
            q["W2"][j,k]=-25 if side==0 else 25
            q["W2"][4,k]=12*dx
            q["W2"][5,k]=12*(1 if j<2 else -1)
            q["b2"][k]=-115
            q["W3"][k,1 if side==0 else 3]=127
    q["b3"]=orig["b3"].copy()
    return q
def store(q):
    for n in NAMES: save(n,q[n])
'''
open('design.py','w').write(code)
exec(code)
store(build())
print('Saved descending interception + ascending centering baseline.')
```
```python
import numpy as np, json
np.savez('original.npz', **{n:load(n) for n in NAMES})
open('notes.md','w').write('Analytic quantized policy design only; no sandbox network evaluation or game simulation. Original in original.npz. Direction units 4/5 retained. Baseline: predict two-cell catch interval while descending; center [4,5] while ascending. h1 encodes twice(midpoint-paddle), h2 gates direction and magnitude. Total budget: 50 passes.\n')
code = '''
import numpy as np
def fold(z):
    z = z % 20
    return z if z < 10 else 19-z
def build(up="center"):
    orig=np.load("original.npz")
    q={n:np.zeros(SHAPES[n],dtype=np.int64) for n in NAMES}
    q["W1"][:,4:6]=orig["W1"][:,4:6]
    q["b1"][5]=127
    for j in range(4):
        dx=1 if j%2==0 else -1
        for c in range(10):
            q["W1"][inp(9,c,0),j]=-2*c
        for r in range(10):
            for c in range(10):
                if j<2:
                    a=fold(c+dx*(8-r)); b=fold(c+dx*(9-r))
                elif up=="center":
                    a,b=4,5
                elif up=="brick3":
                    a=fold(c+dx*(r+1)); b=fold(c+dx*(r+2))
                elif up=="top":
                    a=fold(c+dx*(r+9)); b=fold(c+dx*(r+10))
                q["W1"][inp(r,c,3),j]=a+b
        for side in range(2):
            k=2*j+side
            q["W2"][j,k]=-25 if side==0 else 25
            q["W2"][4,k]=12*dx
            q["W2"][5,k]=12*(1 if j<2 else -1)
            q["b2"][k]=-115
            q["W3"][k,1 if side==0 else 3]=127
    q["b3"]=orig["b3"].copy()
    return q
def store(q):
    for n in NAMES: save(n,q[n])
'''
open('design.py','w').write(code)
exec(code)
store(build())
print('Saved descending interception + ascending centering baseline.')
```
