"""Deterministic tasks for Chat Completions. No model-produced code is executed."""
import ast
import hashlib
import json
import operator
import random
from dataclasses import asdict, dataclass

COUNTS = dict(code=100, repair=50, math=75, tool=75, structured=50, workflow=75, retrieval=75)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Case:
    key: str
    family: str
    prompt: str
    answer: object
    followup: str = ""
    final: str = ""
    files: tuple = ()

    @property
    def category(self):
        return self.key.split("-")[0]

    @property
    def split(self):
        return self.key.split("-")[1]

    def fingerprint(self):
        return digest(canonical(asdict(self)))


# The response language is a closed set of integer expressions. Parse syntax
# once, check every node (including unreachable branches), then interpret it.
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
FUNCS = {"min": min, "max": max, "abs": abs}


def expression(source):
    if len(source) > 512:
        raise ValueError("long expression")
    tree = ast.parse(source.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("too many operations")

    def build(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
            return lambda x, y: node.value
        if isinstance(node, ast.Name) and node.id in ("x", "y"):
            return (lambda x, y: x) if node.id == "x" else (lambda x, y: y)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            arg = build(node.operand)
            return lambda x, y: -arg(x, y)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            a, b, op = build(node.left), build(node.right), BINARY[type(node.op)]
            return lambda x, y: op(a(x, y), b(x, y))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            a, b, op = build(node.left), build(node.comparators[0]), COMPARE[type(node.ops[0])]
            return lambda x, y: op(a(x, y), b(x, y))
        if isinstance(node, ast.IfExp):
            test, a, b = build(node.test), build(node.body), build(node.orelse)
            return lambda x, y: a(x, y) if test(x, y) else b(x, y)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS
                and not node.keywords and len(node.args) >= (1 if node.func.id == "abs" else 2)):
            fn, args = FUNCS[node.func.id], [build(arg) for arg in node.args]
            return lambda x, y: fn(*(arg(x, y) for arg in args))
        raise ValueError("unsupported syntax")

    return build(tree.body)


def parse_object(text):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)
    return json.loads(text, object_pairs_hook=unique)


def grade(case, text):
    """Return a failure reason or None. Tool requests are checked by run.py."""
    text = text.strip()
    try:
        if case.category == "structured":
            return None if canonical(parse_object(text)) == canonical(case.answer) else "wrong_json"
        if case.category not in ("code", "repair"):
            return None if text == case.answer else "wrong_answer"
        if case.category == "repair":
            change = parse_object(text)
            if not isinstance(change, dict) or set(change) != {"path", "old", "new"}:
                return "patch_format"
            path, old, new = change["path"], change["old"], change["new"]
            # Apply the single-line edit only to the supplied in-memory fixture.
            files = dict(case.files)
            if path != case.files[0][0] or old != files[path].splitlines()[-1] or not isinstance(new, str):
                return "patch_target"
            if not new.startswith("    return ") or len(new.splitlines()) != 1:
                return "patch_format"
            files[path] = files[path].replace(old, new)
            text = files[path].splitlines()[-1][11:]
        fn = expression(text)
        for x, y, expected in case.answer:
            actual = fn(x, y)
            if type(actual) is not int or actual != expected:
                return "hidden_test"
        return None
    except (ArithmeticError, TypeError, ValueError, KeyError, SyntaxError, RecursionError):
        return "invalid_output"


RULES = ("Use x, y, integer literals, +, -, *, //, %, comparisons, if/else, min, max and abs. "
         "Return only one Python integer expression, no assignment or Markdown.")


def coding(key, i, hold, rng):
    a, b = i + 2, rng.randrange(2, 25)
    specs = [
        (f"Clamp x to the inclusive interval from -{a} to y+{b}.", lambda x, y: min(max(x, -a), y+b)),
        (f"Charge {a} per unit for the first y units, {b} thereafter. Negative demand x means zero.",
         lambda x, y: a*min(max(x, 0), y)+b*max(x-y, 0)),
        (f"How many full or partial boxes of size {a} hold max(0,x+y) items?",
         lambda x, y: (max(0, x+y)+a-1)//a),
        (f"Find the nonnegative distance between x and y after subtracting a tolerance of {a}, floored at zero.",
         lambda x, y: max(0, abs(x-y)-a)),
        (f"Round x down to the closest multiple of {a} and add y.", lambda x, y: x//a*a+y),
        (f"Pay y plus a bonus of {a} if x is divisible by {b}, otherwise pay y.", lambda x, y: y+(a if x % b == 0 else 0)),
        (f"Return the median of x, y and {a}.", lambda x, y: sorted((x, y, a))[1]),
        (f"Map x+y to the range 1 through {a} by wrapping every {a} integers.", lambda x, y: (x+y-1) % a+1),
    ]
    unseen = [
        (f"Return {a} times the difference between x and y if x exceeds y, else {b} times the opposite difference.",
         lambda x, y: a*max(x-y, 0)+b*max(y-x, 0)),
        (f"Return the shorter distance around a circular dial with {a} marks between x and y. Indices wrap.",
         lambda x, y: min((x-y) % a, (y-x) % a)),
    ]
    family = i % (len(unseen) if hold else len(specs))
    prompt, fn = (unseen if hold else specs)[family]
    pairs = [(x, y) for x in (-2*a, -a-1, -1, 0, 1, a-1, a, a+1, b, 2*a+3) for y in (0, 1, a, b+1)]
    pairs.extend((rng.randrange(-500, 500), rng.randrange(500)) for _ in range(24))
    return Case(key, f"expression-{hold}-{family}", f"x is an integer and y is a nonnegative integer. {prompt} {RULES}",
                [(x, y, fn(x, y)) for x, y in pairs])


def repair(key, i, hold, rng):
    a = i+3
    variants = [
        ("pages", f"Count pages of {a} entries to contain x+y records including a partial page.",
         f"(x + y) // {a}", lambda x, y: (x+y+a-1)//a),
        ("balance", f"Subtract y and a flat fee of {a} from x without going below zero.",
         f"min(0, x - y - {a})", lambda x, y: max(0, x-y-a)),
        ("reserve", f"Return x unless x exceeds y, then charge x plus a fee of {a}.",
         f"x + {a} if x >= y else x", lambda x, y: x+a if x > y else x),
        ("units", f"Charge {a} times the number of items above allowance y.",
         f"max(0, x - y * {a})", lambda x, y: max(0, x-y)*a),
    ]
    if hold:
        variants = [("bucket", f"Assign item x to one of {a} buckets after adding offset y. Use zero-based wrapping.",
                     f"x + y % {a}", lambda x, y: (x+y) % a)]
    name, request, broken, fn = variants[i % len(variants)]
    files = ((f"src/{name}.py", f"def {name}(x, y):\n    return {broken}"),
             ("src/main.py", f"from .{name} import {name}\n\ndef price(n, m):\n    return {name}(n, m)"))
    prompt = (f"Fix the implementation of {name}. Inputs are nonnegative integers. {request} "
              'Reply only with JSON {"path":"...", "old":"...", "new":"..."}. Replace just the faulty return line. '
              "Include four spaces of indentation in both old and new. " + RULES.split("Return only")[0] +
              "\n" + "\n".join(f"{path}\n{code}" for path, code in (files if i % 2 else files[::-1])))
    inputs = [(0, 0), (a, a), (1, a), (a, 0), (a+1, a), (2*a+2, 1)]
    inputs.extend((rng.randrange(500), rng.randrange(500)) for _ in range(24))
    return Case(key, name, prompt, [(x, y, fn(x, y)) for x, y in inputs], files=files)


def short_task(key, i, hold, rng):
    category = key.split("-")[0]
    a, b, c = rng.randint(41, 198), rng.randint(3, 18), rng.randint(2, 12)
    ref = f"{rng.choice(['MT', 'XL', 'AR'])}-{100+i}"
    if category == "math":
        if hold:
            a = 120 + i * 7
        tasks = [
            ("rate", f"{b} trucks each deliver {a} items, then {c} items are returned. How many remain?", a*b-c),
            ("remainder", f"Of {a} seats, {b} are reserved. How many complete groups of {c} can sit in the rest?", (a-b)//c),
            ("minutes", f"How many minutes from {b:02}:48 to {b+3:02}:{c:02} on the same day?", 132+c),
            ("average", f"The mean of {b} values is {a}. One value is {c}. What is the sum of all other values?", a*b-c),
        ]
        if hold:
            tasks = [("cycles", f"The next run is in {c} minutes and runs repeat every {b} minutes. "
                       f"How many runs start in the next {a} minutes, including the endpoint?", 1+(a-c)//b)]
        family, question, answer = tasks[i % len(tasks)]
        return Case(key, family, question+" Return just an integer.", str(answer))
    if category == "structured":
        if hold:
            prompt = f"For {ref} emit only JSON with key id and key limits containing {b} and {a} in descending order."
            return Case(key, "limits", prompt, {"id": ref, "limits": [a, b]})
        if i % 2:
            return Case(key, "inventory", f"Batch {ref} has {a} items, {b} damaged. Output only a JSON object "
                        "with batch (string) and usable (integer).", {"batch": ref, "usable": a-b})
        return Case(key, "status", f"Order {ref} needs {b} seats. {c} seats remain. Return only JSON with keys "
                    "order (string) and fits (boolean).", {"order": ref, "fits": b <= c})
    if category == "workflow":
        if hold:
            return Case(key, "transfer", f"Project {ref} has {a} credits. Transfer {b} out. Reply only with the balance.",
                        str(a-b), f"Reverse that transfer and debit {c}. Reply only with project ID, slash, and balance.", f"{ref}/{a-c}")
        if i % 2:
            return Case(key, "queue", f"Queue {ref} has {a} tickets. Close {b}. Reply only with the remaining count.",
                        str(a-b), f"Reopen {c}. Reply only with the queue name followed by = and the new count.", f"{ref}={a-b+c}")
        return Case(key, "record", f"Remember order {ref}, quantity {a}, price {b}. Reply only with the order ID.",
                    ref, f"Change price to {c}. Reply only with the revised total as an integer.", str(a*c))
    field = "rack" if hold else ("quantity" if i % 2 else "zone")
    final = f"R{b}-{c}" if hold else (str(a) if field == "quantity" else f"Z{b}{c}")
    return Case(key, field, f"Look up the {field} of item {ref} with the appropriate tool. "
                "Call exactly one function, then reply with the value alone.",
                {"name": "get_"+field, "arguments": {"item": ref}}, canonical({field: final}), final)


def retrieval(split, count):
    # Reuse the same document prefix for each length, as in a document QA session.
    rng = random.Random("manifest-" + split)
    names = [f"DX{n:04}" for n in range(1500)]
    rng.shuffle(names)
    tags = [f"V{n:05}" for n in rng.sample(range(10000, 99999), len(names))]
    lines = [f"{name} | {tags[n]} | {names[n//2]}" for n, name in enumerate(names)]
    for i in range(count):
        size = (180, 360, 720, 1440)[4*i//count]
        index = (i*73+11) % size
        if split == "hold":
            query, answer = f"Which package has tag {tags[index]}?", names[index]
            family = "reverse"
        elif i % 2:
            query, answer = f"What is the tag of the parent of {names[index]}?", tags[index//2]
            family = "parent"
        else:
            query, answer = f"What is the tag of {names[index]}?", tags[index]
            family = "direct"
        manifest = "\n".join(lines[:size])
        yield Case(f"retrieval-{split}-{i:03}", family, "Package | tag | parent package\n"+manifest+
                   "\n"+query+" Return only the identifier.", answer)


def inventory():
    """Independent, growing document with lookups distributed across its length."""
    rng = random.Random("inventory-v1")
    sizes = (210, 420, 840, 1680)
    devices, labels, slots = (rng.sample(range(10000, 100000), sizes[-1]) for _ in range(3))
    records = [(f"D{d}", f"L{l}", f"S{s}") for d, l, s in zip(devices, labels, slots)]
    rows = [" | ".join(record) for record in records]
    for size in sizes:
        document = "Device | label | slot\n" + "\n".join(rows[:size])
        for i in range(16):
            # One target in each sixteenth. Alternate forward and reverse
            # queries so every quarter tests both directions.
            device, label, slot = records[rng.randrange(i * size // 16, (i + 1) * size // 16)]
            if i % 2:
                family, query, answer = "slot-owner", f"Which device is in slot {slot}?", device
            else:
                family, query, answer = "device-label", f"What is the label for device {device}?", label
            yield Case(f"inventory-context-{size:04}-{i:02}", family,
                       document + "\n" + query + " Return only the identifier.", answer)


def cases(split):
    if split == "context":
        yield from inventory()
        return
    if split not in ("dev", "hold"):
        raise ValueError("unknown partition")
    hold = split == "hold"
    for category, total in COUNTS.items():
        count = total//5 if hold else total*4//5
        if category == "retrieval":
            yield from retrieval(split, count)
            continue
        for i in range(count):
            key = f"{category}-{split}-{i:03}"
            rng = random.Random(key)
            fn = {"code": coding, "repair": repair}.get(category, short_task)
            yield fn(key, i, hold, rng)
