"""TManual tracing UI and headless measurement storage."""

def measurement(*args, **kwargs):
    from tmanual.measurement import measurement as run
    globals()['measurement'] = run
    return run(*args, **kwargs)

def postanalysis(*args, **kwargs):
    from tmanual.postanalysis import postanalysis as run
    globals()['postanalysis'] = run
    return run(*args, **kwargs)

def gui(*args, **kwargs):
    from tmanual.gui import gui as run
    # Importing UI submodules registers them on the package; retain the original
    # public callable API after loading the GUI.
    from tmanual.measurement import measurement as measure
    from tmanual.postanalysis import postanalysis as analyze
    globals()['measurement'] = measure
    globals()['postanalysis'] = analyze
    globals()['gui'] = run
    return run(*args, **kwargs)

def __getattr__(name):
    from importlib import import_module
    if name in {'zoom_func', 'output_measurement'}:
        module = import_module('tmanual.measurement')
        globals()['measurement'] = module.measurement
        return getattr(module, name)
    if name in {'tunnel_draw', 'outlined_text', 'object_drawing', 'image_format', 'ImgData'}:
        return getattr(import_module('tmanual.image'), name)
    raise AttributeError(name)

__all__ = ['measurement', 'postanalysis', 'gui']

