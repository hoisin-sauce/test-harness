from pathlib import Path

WS = Path(".")
MS = WS / "whack26" / "model_search"

p = MS / "types.py"
s = p.read_text(encoding="utf-8")
s = s.replace('Literal["none", "log1p", "sqrt"]', 'Literal["none", "log1p", "sqrt", "log"]')
p.write_text(s, encoding="utf-8")

p = MS / "fit.py"
s = p.read_text(encoding="utf-8")
s = s.replace('_FEATURE_TRANSFORMS = {"none", "log1p", "sqrt"}',
              '_FEATURE_TRANSFORMS = {"none", "log1p", "sqrt", "log"}')
s = s.replace('_TARGET_TRANSFORMS = {"none", "log1p", "sqrt"}',
              '_TARGET_TRANSFORMS = {"none", "log1p", "sqrt", "log"}')
s = s.replace(
    '    if transform == "log1p":\n'
    '        if np.any(array <= -1.0):\n'
    '            raise FitError("log1p target transform requires values > -1")\n'
    '        return np.log1p(array)',
    '    if transform == "log1p":\n'
    '        if np.any(array <= -1.0):\n'
    '            raise FitError("log1p target transform requires values > -1")\n'
    '        return np.log1p(array)\n'
    '    if transform == "log":\n'
    '        if np.any(array <= 0.0):\n'
    '            raise FitError("log target transform requires positive values")\n'
    '        return np.log(array)')
s = s.replace(
    '    if transform == "log1p":\n'
    '        return np.expm1(np.clip(array, -700.0, 700.0))',
    '    if transform == "log1p":\n'
    '        return np.expm1(np.clip(array, -700.0, 700.0))\n'
    '    if transform == "log":\n'
    '        return np.exp(np.clip(array, -700.0, 700.0))')
s = s.replace(
    '    if transform == "log1p":\n'
    '        return np.log1p(clipped)\n'
    '    return np.sqrt(clipped)',
    '    if transform == "log1p":\n'
    '        return np.log1p(clipped)\n'
    '    if transform == "log":\n'
    '        return np.log(np.maximum(values, 1e-12))\n'
    '    return np.sqrt(clipped)')
p.write_text(s, encoding="utf-8")

p = MS / "candidates.py"
s = p.read_text(encoding="utf-8")
s = s.replace('_TARGET_TRANSFORMS = ("none", "log1p", "sqrt")',
              '_TARGET_TRANSFORMS = ("none", "log1p", "sqrt", "log")')
s = s.replace(
    '        elif transform == "log1p" and minimum > -1.0:\n'
    '            options.append(transform)',
    '        elif transform == "log1p" and minimum > -1.0:\n'
    '            options.append(transform)\n'
    '        elif transform == "log" and minimum > 0.0:\n'
    '            options.append(transform)')
p.write_text(s, encoding="utf-8")
