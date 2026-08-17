"""Models module for Memory-Augmented JEPA-MoA architecture."""

from models.encoder import (
    CHARMJEPAAEncoder,
    EMATargetNetwork,
    CHARMJEPAModule,
    ChannelAwarePositionEmbedding,
    BlockMaskGenerator
)
from models.experts import (
    SpecialistLSTMHead,
    MixtureOfAgents,
    ExpertTrainer
)
from models.hem_loss import (
    HardExampleMiningLoss,
    AdaptiveHEMLoss,
    BalancedHEMLoss
)
from models.router import (
    HierarchicalMemoryRouter,
    UncertaintyAwareGate
)
from models.full_system import (
    MemoryAugmentedJEPAMoA,
    FullSystemTrainer
)

__all__ = [
    # Encoder
    'CHARMJEPAAEncoder',
    'EMATargetNetwork',
    'CHARMJEPAModule',
    'ChannelAwarePositionEmbedding',
    'BlockMaskGenerator',
    
    # Experts
    'SpecialistLSTMHead',
    'MixtureOfAgents',
    'ExpertTrainer',
    
    # HEM Loss
    'HardExampleMiningLoss',
    'AdaptiveHEMLoss',
    'BalancedHEMLoss',
    
    # Router
    'HierarchicalMemoryRouter',
    'UncertaintyAwareGate',
    
    # Full System
    'MemoryAugmentedJEPAMoA',
    'FullSystemTrainer'
]
