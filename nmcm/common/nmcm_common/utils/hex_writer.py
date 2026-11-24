class HexWriter:
    def __init__(self, filename: str):
        """
        Constructor of the class HexWriter

        Checks fileending is valid .hex. The trainable image is written next to
        the model image with ``_trainable`` appended to the file name
        (``model.hex`` and ``model_trainable.hex``).

        Parameters:
        filename (str): filename and path e.g. ./test.hex

        Raises:
        File is no .hex: If file ends not with .hex
        """
        self.filename = filename

        if self.filename.split(".")[-1] != "hex":
            raise ValueError(f"Hex-file '{self.filename}' is missing the '.hex' file extension")

        self.filename_trainable = self.filename[: -len(".hex")] + "_trainable.hex"

    def write(self, model: bytes, trainable: bytes) -> list[str]:
        """
        Creates or overwrites both output files.

        Despite their extension the files are raw binary images (as they always
        were): the model image and the trainable image the C++ runtime loads.

        Parameters:
        model (bytes): the model image
        trainable (bytes): the trainable image

        Returns:
        list[str]: the two file names
        """
        with open(self.filename, "wb") as outfile:
            outfile.write(model)
        with open(self.filename_trainable, "wb") as outfile:
            outfile.write(trainable)
        return [self.filename, self.filename_trainable]
