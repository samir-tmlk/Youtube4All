"""What sets the realistic avatars apart in their textures. Their meshes are made by woman_b.py and man_a.py."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Look:
    #: Colour of hands and arms (sRGB); the face brings its own.
    tone: tuple = (0.635, 0.426, 0.330)
    #: A factor on all skin.
    skin: tuple = (1.0, 1.0, 1.0)
    #: One plain colour that skin of any tone stands out from.
    shirt: tuple = (0.870, 0.870, 0.860)
    #: A factor on the trousers of woman-a.
    trousers: tuple = (0.80, 0.80, 0.82)
    #: Face shapes that the face keeps a little of at rest.
    resting: tuple = (("mouthSmile", 0.07),)
    #: Brows, stubble, lips and short hair of a man.
    man: bool = False


WOMAN_B = Look()
MAN_A = Look(
    tone=(0.585, 0.385, 0.297),
    shirt=(0.170, 0.210, 0.285),
    trousers=(0.98, 1.00, 1.05),
    skin=(0.935, 0.945, 0.955),
    resting=(("mouthSmile", 0.05), ("eyeSquint", 0.16), ("browDown", 0.20)),
    man=True,
)
