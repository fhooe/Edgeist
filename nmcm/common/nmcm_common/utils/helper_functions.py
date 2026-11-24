def Sizeof(datatype: str) -> int:
    """
    Returns the size of a datatype in byte

    Parameters:
    datatype (str): Name of the datatype

    Returns:
    int: The size of the datatype in byte

    Raises:
    Unknown Type: XX: If the datatype is not defined in match case
    """
    match datatype:
        case "uint32_t":
            return 4
        case "uint16_t":
            return 2
        case "int16_t":
            return 2
        case "uint8_t":
            return 1
        case "int8_t":
            return 1
        case "float32_t":
            return 4
        case "float16_t":
            return 2
        case _:
            raise TypeError(f"Unknown type '{datatype}'")
