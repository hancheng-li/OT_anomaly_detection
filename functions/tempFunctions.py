import numpy as np
import sklearn.metrics as metrics

from centralFunctions import roundToSigFig, calcMaxAvSI_helper, calcAUC

### temp functions from OTLuminosityCheck.ipynb
def getThreshold(scoreBkg, scoreSigList, INTERPOLATE=True):
    """
    Calculates the raw tpr, fpr, and threshold values for each background to signal type pairing.
    It standardizes the tpr and interpolates the fpr and threshold values. 
    
    Background efficiency (aka FPR or eps_B), Signal efficiency (aka TPR or eps_S)

    Inputs:
      scoreBkg:      Anomaly score values for N background events; shape (N,)
      scoreSigList:  List of anomaly score values for each signal type case; Length=nCases
                    scoreSigList[i] is the anomaly score for M signal events of the ith signal type case; shape (M,)
      INTERPOLATE:   Whether to interpolate to a standard array of TPR values

    Outputs:
      fprList:       List of FPR arrays for each background to signal type pairing; Length=nCases
                    fprList[i] is an array of shape (Q,) with Q>2
      tprList:       List of TPR arrays for each background to signal type pairing; Length=nCases
                    tprList[i] is an array of shape (Q,) with Q>2
      thresholdList: List of threshold arrays for each background to signal type pairing; Length=nCases
                    thresholdList[i] is an array of shape (Q,) with Q>2
    """

    #-- Preliminaries --#
    nCases    = len(scoreSigList) # Number of signal cases
    fprList, tprList, thresholdList, fpr_raw_list, tpr_raw_list, threshold_raw_list = [], [], [], [], [], [] # Create lists to store results

    #-- Loop over signal cases --#
    for i in range(nCases):
      scoreSig = scoreSigList[i]

      #-- Calculate AUC (and, internally, label and score inputs for sklearn's function) --#
      _, labels, scores = calcAUC(scoreBkg, scoreSig)

      #-- Calculate other ROC curve metrics --#
      fpr_raw, tpr_raw, threshold_raw = metrics.roc_curve(labels, scores)

      if INTERPOLATE:
        #https://stats.stackexchange.com/questions/186337/average-roc-for-repeated-10-fold-cross-validation-with-probability-estimates
        base_tpr = np.linspace(0, 1, 101) # 0.00, 0.01, ..., 1.0
        tpr = base_tpr
        fpr       = np.interp(base_tpr, tpr_raw, fpr_raw)
        threshold = np.interp(base_tpr, tpr_raw, threshold_raw)
      else:
        fpr = fpr_raw
        tpr = tpr_raw
        threshold = threshold_raw

      fprList.append(fpr)
      tprList.append(tpr)
      thresholdList.append(threshold)
      fpr_raw_list.append(fpr_raw)
      tpr_raw_list.append(tpr_raw)
      threshold_raw_list.append(threshold_raw)

    return fprList, tprList, thresholdList, fpr_raw_list, tpr_raw_list, threshold_raw_list

def getRepeatAvStd_threshold(scoreDict, sigAliasList=['sig_A', 'sig_h0', 'sig_hch', 'sig_LQ'], NREPEAT=5, scoreNameList=['score_min']):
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
            for quantity in ['fpr', 'threshold']:
                # print(key, qAlias, name, quantity)
                name = 'ROC_metric_'+sigAlias
                qArr = np.array([scoreDict[key][name][scorename][quantity] for key in REPEATLIST ])

                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]         = {}
                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]['mean'] = qArr.mean(axis=0)
                scoreDict['avStdQuantities'][sigAlias][scorename][quantity]['std']  = qArr.std(axis=0)


### temp functions from BaselineOT.ipynb
def embedEvent(dataDict, repeat='repeat0', eventType='bkgEvents1'):
    """
    Take raw event information (N, 19, 3) and summarize each event as a point in new 3D tot_pT, MET, tot_mult space i.e. (N,3)  
    """
    tot_pT   = np.sum(dataDict[repeat][eventType][:,:,0], axis=1)           #shape=(N,)
    MET      = dataDict[repeat][eventType][:,0,0]                           #shape=(N,)
    tot_mult = np.count_nonzero(dataDict[repeat][eventType][:,:,0], axis=1) #shape=(N,)

    N = tot_pT.shape[0]
    sample = np.column_stack((tot_pT, MET, tot_mult)) #shape=(N,3)
    
    return sample


def singlePointEventOTDistanceMatrix(referenceSample, testSample):
    """
    referenceSample: shape=(N,3)
    testSample:      shape=(M,3)

    return dist  shape=(N,)
    """
    OTdistMatrix = np.sqrt(np.sum((referenceSample[:, np.newaxis, :] - testSample[np.newaxis, :, :]) ** 2, axis=-1)) # shape=(N,M)
    
    return OTdistMatrix

### temp functions from GetAllOTResults.ipynb

def event_to_ensemble_dist(wXY, EVENT_TO_ENSEMBLE_TYPE, AXIS=0, quantiles=None):
    """
    Calculate the event to ensemble distance.
    wXY should be an NxN matrix where wXY[i,j] is the OT distance between X[i] and Y[j]
    AXIS=0 assumes that X events are the reference population (i.e. ensemble)
    """
    if EVENT_TO_ENSEMBLE_TYPE=='MAX':
        return np.max(wXY, axis=AXIS)
    elif EVENT_TO_ENSEMBLE_TYPE=='MIN':
        return np.min(wXY, axis=AXIS)
    elif EVENT_TO_ENSEMBLE_TYPE=='MEAN':
        return np.mean(wXY, axis=AXIS)
    elif EVENT_TO_ENSEMBLE_TYPE=='QMIN':
        assert quantiles is not None, 'ERROR: Please specify quantiles to calculate (array-like object)'
        return np.quantile(wXY, quantiles, axis=AXIS, method='median_unbiased') # shape=(number of quantiles, number of Y events)
    else:
        print("ERROR: Invalid EVENT_TO_ENSEMBLE_TYPE ",EVENT_TO_ENSEMBLE_TYPE)
        return 0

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


### temp functions from paperPlots/resultsForPaper_plots_scalingWithN.ipynb

def load_nested_npz(file_path): # The following function was written by Gemini
    """
    Loads an npz file and reconstructs a nested dictionary structure.
    Assumes keys are stored in 'path/to/data' format.
    """
    data = np.load(file_path, allow_pickle=True)
    nested_dict = {}

    for key in data.files:
        keys = key.split('/')  # Split the flattened key into levels
        current_level = nested_dict
        
        # Traverse/create the dictionary path
        for part in keys[:-1]:
            if part not in current_level:
                current_level[part] = {}
            current_level = current_level[part]
        
        # Assign the actual data to the leaf node
        val = data[key]
        # If it's a 0-d array (common with pickled objects), extract the item
        current_level[keys[-1]] = val.item() if val.ndim == 0 else val

    return nested_dict