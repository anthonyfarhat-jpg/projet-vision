def merge_digits(symbols):
    result = []
    num = ""

    for s in symbols:
        if s.isdigit():
            num += s
        else:
            if num:
                result.append(num)
                num = ""
            result.append(s)

    if num:
        result.append(num)

    return result