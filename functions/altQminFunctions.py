import numpy as np
from centralFunctions import roundToSigFig, calcMaxAvSI_helper

### Used in GetAllOTResults.ipynb

def getRepeatAvStd(scoreDict, sigAliasList=['sig_A', 'sig_h0', 'sig_hch', 'sig_LQ'], NREPEAT=5, scoreNameList=['score_min']):
    """
    Calculates average and standard deviation over repeats for the various ROC metrics: auc, fpr, SI, fprInv, F1.
    For auc, the av and std are each a single number. Whereas, for fpr, SI, fprInv, F1 the av and std will each be arrays of the same respective size.
    
    Inputs:
      scoreDict:  Dictionary containing ROC metrics (auc, fpr, SI, fprInv, F1) for all signal cases. There are NREPEAT copies.
                  Structure is assumed to be like the following:
                      scoreDict['repeat0']
                                          ['ROC_metric_%s']%sigAliasList[0]
                                                  [scoreNameList[0]]
                                                          ['auc']    # Shape = (NREPEAT,)
                                                          ['fpr']    # Shape = (NREPEAT,n_Thresholds)
                                                          ['SI']     # Shape = (NREPEAT,n_Thresholds)
                                                          ['fprInv'] # Shape = (NREPEAT,n_Thresholds)
                                                          ['F1']     # Shape = (NREPEAT,n_Thresholds)
                                                  ...
                                          ...
                                          ['ROC_metric_%s']%sigAliasList[3]
                      scoreDict['repeat1']
                      ...
                      scoreDict['repeat%s'%NREPEAT]
    
      sigAliasList:  List of signal type alias
          NREPEAT:  Number of repeated test sample sets.
      QMIN_COND:   Whether or not we are calculating quantile minimum results, if so, there will be another 
                   key between scoreDict['repeati'] and ['ROC_metric_...']
    
    NOTE: Assumes that calcROCmetrics() was calculated with INTERPOLATE=True => TPR is fixed to baseTPR.
          This means n_Thresholds=101, corresponding to using baseTPR = np.linspace(0,1,101).
    
    Outputs:
      N/a, updates scoreDict with values under key 'avStdQuantities' for each signal type. For example,
          scoreDict['avStdQuantities']['sig_A']['auc']['mean']
                                                      ['std']
    """
    REPEATLIST = ['repeat%d'%i for i in range(NREPEAT)]
    scoreDict['avStdQuantities'] = {}

    # Loop over signal types
    for sigAlias in sigAliasList:
        scoreDict['avStdQuantities'][sigAlias]                 = {}
        
        for scorename in scoreNameList:
            scoreDict['avStdQuantities'][sigAlias][scorename]  = {}
            
            # Get average and std of desired quantities
            for quantity in ['auc', 'fpr', 'SI', 'fprInv', 'F1']:
                # print(key, qAlias, name, quantity)
                name = 'ROC_metric_'+sigAlias
                qArr = np.array([scoreDict[key][name][scorename][quantity] for key in REPEATLIST ])
                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]         = {}
                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]['mean'] = qArr.mean(axis=0)
                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]['std']  = qArr.std(axis=0)

def calcMaxAvSI(scoreDict, sigAliasList=['sig_A', 'sig_h0', 'sig_hch', 'sig_LQ'], minTPR=0.05, NSIGFIGS=4, SIMPLE=False, scorename='score_min'):
    
  print("Max SI (TPR):")
  # Loop over signal types
  for alias in sigAliasList:

    #-- Get SI curve components --#
    av_si  = scoreDict['avStdQuantities'][alias][scorename]['SI']['mean']
    std_si = scoreDict['avStdQuantities'][alias][scorename]['SI']['std']

    #-- Get max av SI, std, and corresponding TPR in range [minTPR, 1] --#
    av_maxSI, std_maxSI, corr_tpr = calcMaxAvSI_helper(av_si, std_si, minTPR=minTPR)

    # Report max in trimmed TPR range
    if SIMPLE:
      print("    %s $\pm$ %s (%s)"%(roundToSigFig(av_maxSI, NSIGFIGS), roundToSigFig(std_maxSI, NSIGFIGS), roundToSigFig(corr_tpr, NSIGFIGS)))
    else:
      print("    %s is %s $\pm$ %s (TPR = %s)"%(alias, roundToSigFig(av_maxSI, NSIGFIGS), roundToSigFig(std_maxSI, NSIGFIGS), roundToSigFig(corr_tpr, NSIGFIGS)))

def calcMaxAvF1(scoreDict, sigAliasList=['sig_A', 'sig_h0', 'sig_hch', 'sig_LQ'], minTPR=0.05, NSIGFIGS=4, SIMPLE=False, scorename='score_min'):

  print("Max F1 (TPR):")
  # Loop over signal types
  for alias in sigAliasList:

    #-- Get F1 curve components --#
    av_f1  = scoreDict['avStdQuantities'][alias][scorename]['F1']['mean']
    std_f1 = scoreDict['avStdQuantities'][alias][scorename]['F1']['std']
    
    #-- Get max av F1, std, and corresponding TPR in range [minTPR, 1] --#
    av_maxF1, std_maxF1, corr_tpr = calcMaxAvSI_helper(av_f1, std_f1, minTPR=minTPR)

    # Report max in trimmed TPR range
    if SIMPLE:
      print("    %s $\pm$ %s (%s)"%(roundToSigFig(av_maxF1, NSIGFIGS), roundToSigFig(std_maxF1, NSIGFIGS), roundToSigFig(corr_tpr, NSIGFIGS)))
    else:
      print("    %s is %s $\pm$ %s (TPR = %s)"%(alias, roundToSigFig(av_maxF1, NSIGFIGS), roundToSigFig(std_maxF1, NSIGFIGS), roundToSigFig(corr_tpr, NSIGFIGS)))
