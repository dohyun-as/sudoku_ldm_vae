from typing import TypedDict, Union, Dict

from jaxtyping import Float
from numpy import ndarray
from PIL.Image import Image


class Example(TypedDict, total=True):
    # NOTE this Image can include a mask as alpha channel (LA or RGBA mode)
    image: Image
    label: Union[int, Dict[str, int]]
    path: str
