from enum import Enum


class ChunkingStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"


class SizeUnit(str, Enum):
    CHARACTER = "character"