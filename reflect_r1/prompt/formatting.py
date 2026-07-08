def format_options(options):
    if options is None:
        return ""
    if isinstance(options, str):
        return options
    if isinstance(options, (list, tuple)):
        return "\n".join(str(option) for option in options)
    return str(options)
