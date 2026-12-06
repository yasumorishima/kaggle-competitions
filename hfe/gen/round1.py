import re, sys, gen, ask
def has(*words):
    return lambda a: all(re.search(r"(?<![\w.])" + re.escape(str(w)) + r"(?![\w]|\.\d)", a.lower()) for w in words)
T = []
im, g = gen.clock();    T.append(dict(id="clock", image=im, gold=g, ok=has(4, 8), prompt="Two of the numbers on this clock face are in the wrong positions. Which two? Answer with the two numbers only."))
im, g = gen.keypad();   T.append(dict(id="keypad", image=im, gold=g, ok=has(5, 8), prompt="Two of the keys on this phone keypad are in the wrong positions. Which two? Answer with the two keys only."))
im, g = gen.calendar(); T.append(dict(id="calendar", image=im, gold=g, ok=has(17, 24), prompt="Two of the dates on this calendar page are in the wrong positions. Which two? Answer with the two dates only."))
im, g = gen.tape();     T.append(dict(id="tape", image=im, gold=g, ok=has(6, 9), prompt="Two of the numbers on this measuring tape are in the wrong positions. Which two? Answer with the two numbers only."))
im, g = gen.ruler();    T.append(dict(id="ruler", image=im, gold=g, ok=has("8.5"), prompt="How long is the pencil, in centimetres? Answer with the number only."))
im, g = gen.cords();    T.append(dict(id="cords", image=im, gold=g["fan"], ok=lambda a, v=g["fan"]: a.strip().strip(".").endswith(str(v)), prompt="Each appliance is plugged into one of the numbered sockets. Which socket is the fan plugged into? Answer with the number only."))
im, g = gen.pile();     T.append(dict(id="pile", image=im, gold=g[0], ok=has(g[0]), prompt="Several sheets of coloured paper lie in a pile on a table. Which colour is the sheet at the very bottom of the pile? Answer with the colour only."))
im, g = gen.shelf();    T.append(dict(id="shelf", image=im, gold=g[1][-5], ok=has(g[1][-5]), prompt="What colour is the 5th book from the right on the middle shelf? Answer with the colour only."))
im, g = gen.tally();    T.append(dict(id="tally", image=im, gold=g, ok=has(g), prompt="A scorekeeper kept count with tally marks. What is the total count shown? Answer with the number only."))
models = sys.argv[2].split(",")
ask.run(T, models, int(sys.argv[3]), sys.argv[1])
