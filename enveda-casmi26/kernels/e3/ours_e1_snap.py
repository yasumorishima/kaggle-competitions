# ours (8 Dec): snapshot of the answer lists right before sanpier's neural rank-1 swap (read by our E1 gate after it)
import shutil as _e1s_sh
try:
    _e1s_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_swap.csv')
    print('[e1-snapshot] submission_pre_swap.csv written', flush=True)
except Exception as _e1s_e:
    print('[e1-snapshot] failed:', repr(_e1s_e), flush=True)
    if not globals().get('IS_RERUN'):
        raise
