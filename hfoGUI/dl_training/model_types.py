"""DL model types and which input each one takes (no PyTorch import: used by the CLI before torch is loaded).

Types 1-5 take a 1-D z-scored trace (type 5 computes its own STFT spectrogram inside the network); type 6
(HFO_2D_CNN) takes a 2-D CWT scalogram produced by --use-cwt preprocessing. Before 2026-12, `train-dl --use-cwt`
without --model-type trained the default 1-D ResNet on scalograms and crashed in conv1d (the README CWT recipe
did exactly that); now --use-cwt selects type 6 unless a type is given, and incompatible combinations are errors.
"""
try:
    from ..batch_status import UsageError
except ImportError:     # loaded as top-level `dl_training.model_types` (hfoGUI/ is on sys.path)
    from hfoGUI.batch_status import UsageError

MODEL_NAMES = {1: 'SimpleCNN', 2: 'ResNet1D', 3: 'InceptionTime', 4: 'Transformer', 5: '2D_CNN (STFT)',
               6: 'HFO_2D_CNN (CWT)'}
DEFAULT_MODEL_TYPE = 2
CWT_MODEL_TYPE = 6
MODEL_TYPE_HELP = ('Model architecture: 1=SimpleCNN, 2=ResNet1D, 3=InceptionTime, 4=Transformer, '
                   '5=2D_CNN (STFT of a 1-D trace), 6=HFO_2D_CNN (CWT scalograms; needs --use-cwt). '
                   'Default: 6 with --use-cwt, else 2')


def _name(model_type):
    return f"{model_type} ({MODEL_NAMES.get(model_type, 'unknown')})"


def resolve_model_type(model_type=None, use_cwt=False, command='train-dl'):
    """Model type to train: 6 if --use-cwt and no type given, else 2; raise UsageError on incompatible options."""
    if model_type is None:
        return CWT_MODEL_TYPE if use_cwt else DEFAULT_MODEL_TYPE
    model_type = int(model_type)
    if model_type not in MODEL_NAMES:
        raise UsageError(f"{command}: unknown --model-type {model_type}; choose 1-6")
    check_cwt_compatible(model_type, use_cwt, command, require_flag_for_cwt_model=True)
    return model_type


def check_cwt_compatible(model_type, use_cwt, command, require_flag_for_cwt_model=True):
    """Raise UsageError if --use-cwt and the model type disagree (model_type None = unknown: nothing to check)."""
    if model_type is None:
        return
    model_type = int(model_type)
    if use_cwt and model_type != CWT_MODEL_TYPE:
        raise UsageError(f"{command}: --use-cwt produces 2-D CWT scalograms, which only model type 6 (HFO_2D_CNN) "
                         f"takes; model type {_name(model_type)} takes a 1-D trace. Use --model-type 6 "
                         f"(or omit --model-type), or drop --use-cwt")
    if require_flag_for_cwt_model and not use_cwt and model_type == CWT_MODEL_TYPE:
        raise UsageError(f"{command}: model type 6 (HFO_2D_CNN) takes CWT scalograms: add --use-cwt "
                         f"(and the recording's --fs)")
