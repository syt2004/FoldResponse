"""Preserve scalar scene settings when passing them through argparse."""


def configuration_argv(settings):
    result=[]
    for key,value in settings.items():
        if value is None or value is False:
            continue
        option='--'+key.replace('_','-')
        # A separate negative exponent, e.g. -3e-05, is otherwise mistaken for
        # another option by argparse's negative-number detection.
        result.append(option if value is True else option+'='+str(value))
    return result
