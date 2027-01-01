"""
Hierarchical clustering algorithms
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AVERAGE', 'COMPLETE', 'LinkageMethod', 'MergeStep', 'SINGLE', 'WARD', 'WPGMA', 'agglomerative_cluster', 'cut_tree_by_height', 'group_indices_by_label']
class LinkageMethod:
    """
    Agglomeration linkage (R hclust method names).

    Members:

      SINGLE : R 'single'.

      COMPLETE : R 'complete'.

      AVERAGE : R 'average'.

      WPGMA : R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.

      WARD : R 'ward.D2'.
    """
    AVERAGE: typing.ClassVar[LinkageMethod]
    """
    R 'average'.
    """

    COMPLETE: typing.ClassVar[LinkageMethod]
    """
    R 'complete'.
    """

    SINGLE: typing.ClassVar[LinkageMethod]
    """
    R 'single'.
    """

    WARD: typing.ClassVar[LinkageMethod]
    """
    R 'ward.D2'.
    """

    WPGMA: typing.ClassVar[LinkageMethod]
    """
    R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.
    """

    __members__: typing.ClassVar[dict[str, LinkageMethod]]
    @typing.overload
    def __eq__(self, other: LinkageMethod, /) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any, /) -> bool:
        ...
    def __getstate__(self, /) -> int:
        ...
    def __hash__(self, /) -> int:
        ...
    def __index__(self, /) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self, /) -> int:
        ...
    @typing.overload
    def __ne__(self, other: LinkageMethod, /) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any, /) -> bool:
        ...
    def __repr__(self, /) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex, /) -> None:
        ...
    def __str__(self, /) -> str:
        ...
    @property
    def name(self, /) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class MergeStep:
    """
    One dendrogram merge (SciPy/fastcluster id convention).
    """
    @property
    def cluster1(self) -> int:
        ...
    @property
    def cluster2(self) -> int:
        ...
    @property
    def distance(self) -> float:
        ...
    @property
    def new_cluster_size(self) -> int:
        ...
def agglomerative_cluster(distances: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], method: LinkageMethod, tie_tolerance: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> list[MergeStep]:
    """
    Agglomerative clustering on a precomputed distance matrix; returns height-sorted merges (matches R stats::hclust). Two distances that differ by at most tie_tolerance are tied (0: exact comparison).
    """
def cut_tree_by_height(merges: collections.abc.Sequence[MergeStep], n_objects: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, tie_tolerance: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> list[int]:
    """
    Cut the dendrogram of n_objects objects at a height (R cutree(h=...) semantics); returns 1-based labels by first appearance. tie_tolerance is the one of the clustering.
    """
def group_indices_by_label(labels: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> list[list[int]]:
    """
    Group 0-based observation indices by cluster label.
    """
AVERAGE: LinkageMethod
"""
R 'average'.
"""

COMPLETE: LinkageMethod
"""
R 'complete'.
"""

SINGLE: LinkageMethod
"""
R 'single'.
"""

WARD: LinkageMethod
"""
R 'ward.D2'.
"""

WPGMA: LinkageMethod
"""
R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.
"""

