from pesq import pesq
from pystoi import stoi
from speechmos import dnsmos

def _mean_error(est_sig, ref_sig):
    """
    Returns the mean error between 2 signals
    """
    err_val = 0

    if len(est_sig) != len(ref_sig):
        raise Exception('Reference and estimate signal should be of same lenght')

    for i in range(len(ref_sig)):
        err_val += abs(est_sig[i] - ref_sig[i])
    
    return (err_val/len(ref_sig))*100

def compare_audio(deg_sig, ref_sig=None, samplerate=16000):
    """
    It compares the reference signal and the degradated signal
    (tipycally signal predicted by the denoising algorithm)
    
    Returns a dictionary containing the following metrics:
        - "pesq"
        - "stoi"
        - "ovrl_mos" (DNSMOS)
        - "sig_mos" (DNSMOS)
        - "bak_mos" (DNSMOS)
        - "p808_mos" (DNSMOS)
        - "meanerr"

    """
    if ref_sig is not None:
        if len(ref_sig) > len(deg_sig):
            ref_sig = ref_sig[:len(deg_sig)]
        else:
            deg_sig = deg_sig[:len(ref_sig)]

    metrics = dnsmos.run(deg_sig, sr=samplerate)

    if ref_sig is not None:
        metrics.update({
            "pesq": pesq(samplerate, ref_sig, deg_sig, 'wb'),
            "stoi": stoi(ref_sig, deg_sig, samplerate, extended=False),
            "meanerr": _mean_error(deg_sig, ref_sig)
        })
    return metrics
