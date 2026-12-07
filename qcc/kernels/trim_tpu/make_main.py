# own code: builds main.py = main_template.py + our tool sources embedded as strings (no competition data).
import os
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, '..', '..', 'tools')
names = ['trace.py', 'loader_l2.py', 'loader_tdec.py', 'loader_direct.py', 'loader_direct.c']
src = {n: open(os.path.join(T, n)).read() for n in names}
tpl = open(os.path.join(H, 'main_template.py')).read()
assert tpl.count('SOURCES = {}') == 1
out = tpl.replace('SOURCES = {}', 'SOURCES = ' + repr(src), 1)
open(os.path.join(H, 'main.py'), 'w').write(out); print('main.py', len(out), 'bytes, sources', names)
