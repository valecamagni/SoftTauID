import glob 
import pandas as pd
from utils import save_to_hdf5, save_to_hdf52
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt

# Get all parquet files 
#test_files = glob.glob("/eos/cms/store/cmst3/group/l1tr/vcamagni/L1TauID/DATA/fromFPtoCLUETaus/m90/test/*.parquet")
#test_files = glob.glob("/eos/home-v/vcamagni/TAUID_multitask/DATA/fromFPtoCLUETaus/MinBias_PU200/test/*.parquet")
test_files = glob.glob("/eos/home-v/vcamagni/TAUID_multitask/DATA/fromFPtoCLUETaus/m90/test/*.parquet")
num_jet_costituents = 16

# Transformer
test_jets = []
samples = {}
count = 0
for file in test_files:
   df = pd.read_parquet(file)
   print(file)
   df['class'] = 1
   #df = df.rename(columns={'genjet_vz_est': 'genjet_vz_const'})
   sample = file.split('/')[-1].split('_')[-3]
   if sample not in samples.keys():
       samples[sample] = 1
   else:
       if samples[sample] > 1000: #19:
           continue
       else:
           samples[sample] += 1
   df['file'] = count
   grouped = df.groupby(['event_idx','jet_idx'])
   # iterate over jets in the current file
   for jet_idx, group in grouped:
        jeteta = group['jet_eta'].iloc[0]
        if abs(jeteta)<=1.52: # BARREL 
            test_jets.append(group)

   
   count = count + 1

final_df = pd.concat(test_jets, ignore_index=True)
print(len(final_df.groupby(['file','event_idx','jet_idx'])))
print(count)
print(samples)
save_to_hdf52(final_df, '/eos/home-v/vcamagni/TAUID_multitask/DATA/testCLUETaus_multitask_SIGNAL_BARREL.h5', max_seq_len = num_jet_costituents)


## NNPuppiTaus
##samples = {}
#labels, scores, pts_reco, etas_reco, pts_gen, etas_gen, event_idx, jet_idx, predictions = [], [], [], [], [], [], [], [], []
#for file in nnpuppitaus_files:
#    df = pd.read_parquet(file)
#    print(file)
#    #sample = file.split('/')[-1].split('_')[-2]
#    #if sample not in samples.keys():
#    #    samples[sample] = 1
#    #else:
#    #    if samples[sample] > 199:
#    #        continue
#    #    else:
#    #        samples[sample] += 1
#    labels.append(df['label'].astype('int').values)
#    scores.append(df['nnscore'].values)
#    pts_reco.append(df['pt'].values)
#    etas_reco.append(df['eta'].values)
#    pts_gen.append(df['genjet_pt'].values)
#    etas_gen.append(df['genjet_eta'].values)
#    event_idx.append(df['event_idx'].values)
#    jet_idx.append(df['jet_idx'].values)
#
#labels = np.concatenate(labels)
#scores = np.concatenate(scores)
#pts_reco = np.concatenate(pts_reco)
#etas_reco = np.concatenate(etas_reco)
#pts_gen = np.concatenate(pts_gen)
#etas_gen = np.concatenate(etas_gen)
#event_idx = np.concatenate(event_idx)
#jet_idx = np.concatenate(jet_idx)
#predictions = (scores >= 0.5).astype(int)
#
#df_nn = pd.DataFrame({
#    'event_idx': event_idx,
#    'jet_idx': jet_idx,
#    'labels': labels,
#    'probabilities': scores,
#    'predictions': predictions, 
#    'pt_reco': pts_reco,
#    'eta_reco': etas_reco,
#    'pt_gen': pts_gen,
#    'eta_gen': etas_gen
#})
#
#print(df_nn.shape[0])
##print(samples)
#df_nn.to_csv('/eos/home-v/vcamagni/L1TauID/model1/DATA/ffNN.csv', index=False)
#print('Data NNPuppiTaus saved to /eos/home-v/vcamagni/L1TauID/model1/DATA/ffNN.csv')




#
##### Descriptive analysis 
#os.makedirs('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots', exist_ok = True)
#df_S = final_df[final_df['class']==1]
#df_B = final_df[final_df['class']==0]
#
## distribuzione numero costituenti
#num_costituents_S = df_S.groupby(["file", "event_idx", "jet_idx"]).size()
#num_costituents_B = df_B.groupby(["file", "event_idx", "jet_idx"]).size()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(num_costituents_S, range = (0, 16), bins = 16, label = "Signal", weights = np.ones_like(num_costituents_S) / num_costituents_S.shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(num_costituents_B, range = (0, 16), bins = 16, label = "Background", weights = np.ones_like(num_costituents_B) / num_costituents_B.shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("# Jet costituents", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("L1PFJets costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/costituents.png')
#
## distribuzione delta R
#df_S['deltaR'] = np.sqrt(df_S['rel_eta']**2 + df_S['rel_phi']**2)
#groupsS = df_S.groupby(['file', 'event_idx', 'jet_idx'])
#deltaR_S = groupsS['deltaR'].mean().reset_index()
#df_B['deltaR'] = np.sqrt(df_B['rel_eta']**2 + df_B['rel_phi']**2)
#groupsB = df_B.groupby(['file', 'event_idx', 'jet_idx'])
#deltaR_B = groupsB['deltaR'].mean().reset_index()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(deltaR_S['deltaR'], range = (0, 0.5), bins = 5, label = "Signal", weights = np.ones_like(deltaR_S['deltaR']) / deltaR_S['deltaR'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(deltaR_B['deltaR'], range = (0, 0.5), bins = 5, label = "Background", weights = np.ones_like(deltaR_B['deltaR']) / deltaR_B['deltaR'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel(r"$\Delta R$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title(r"$\Delta R$ (PF particle, Jet)", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/deltaR_costituents.png')
#
#
## distribuzione response
#df_S['response'] = df_S['jet_pt'] / df_S['genjet_pt']
#groupsS = df_S.groupby(['file', 'event_idx', 'jet_idx'])
#respS = groupsS['response'].first().reset_index()
#
#df_B['response'] = df_B['jet_pt'] / df_B['genjet_pt']
#groupsB = df_B.groupby(['file', 'event_idx', 'jet_idx'])
#respB = groupsB['response'].first().reset_index()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(respS['response'], range = (0, 10), bins = 20, label = "Signal", weights = np.ones_like(respS['response']) / respS['response'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(respB['response'], range = (0, 10), bins = 20, label = "Background", weights = np.ones_like(respB['response']) / respB['response'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel(r"$\frac{p_T^{RECO}}{p_T^{GEN}}$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title(r"Response", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/response.png')
#
#
## distribuzione pt
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S['pt'], range = (0, 50), bins = 20, label = "Signal", weights = np.ones_like(df_S['pt']) / df_S['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B['pt'], range = (0, 50), bins = 20, label = "Background", weights = np.ones_like(df_B['pt']) / df_B['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel(r"$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title(r"$p_T$ L1PFJets costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_costituents.png')
#
#
## distribuzione vz
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S['vz'], range = (-2, 2), bins = 5, label = "Signal", weights = np.ones_like(df_S['vz']) / df_S['vz'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B['vz'], range = (-2, 2), bins = 5, label = "Background", weights = np.ones_like(df_B['vz']) / df_B['vz'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel(r"$vz$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title(r"$v_z$ L1PFJets costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/vz_costituents.png')
#
#
## distribuzione jet reco pt
#groupsS = df_S.groupby(['file', 'event_idx', 'jet_idx'])['jet_pt'].first().reset_index()
#groupsB = df_B.groupby(['file', 'event_idx', 'jet_idx'])['jet_pt'].first().reset_index()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(groupsS['jet_pt'], range = (5, 90), bins = 25, label = "Signal", weights = np.ones_like(groupsS['jet_pt']) / groupsS['jet_pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(groupsB['jet_pt'], range = (5, 90), bins = 25, label = "Background", weights = np.ones_like(groupsB['jet_pt']) / groupsB['jet_pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel(r"jet $p_T^{RECO}$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title(r"$p_T^{RECO} - L1PFJets$", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'lower center')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/jet_pt.png')
#
#
## distribuzione numero costituenti carichi
#num_costituents_S = df_S[df_S['charge']!=0].groupby(["file", "event_idx", "jet_idx"]).size()
#num_costituents_B = df_B[df_B['charge']!=0].groupby(["file", "event_idx", "jet_idx"]).size()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(num_costituents_S, range = (0, 16), bins = 16, label = "Signal", weights = np.ones_like(num_costituents_S) / num_costituents_S.shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(num_costituents_B, range = (0, 16), bins = 16, label = "Background", weights = np.ones_like(num_costituents_B) / num_costituents_B.shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("# Charged costituents", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("L1PFJets charged costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/charged_costituents.png')
#
#
## distribuzione numero costituenti neutri
#num_costituents_S = df_S[df_S['charge']==0].groupby(["file", "event_idx", "jet_idx"]).size()
#num_costituents_B = df_B[df_B['charge']==0].groupby(["file", "event_idx", "jet_idx"]).size()
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(num_costituents_S, range = (0, 16), bins = 16, label = "Signal", weights = np.ones_like(num_costituents_S) / num_costituents_S.shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(num_costituents_B, range = (0, 16), bins = 16, label = "Background", weights = np.ones_like(num_costituents_B) / num_costituents_B.shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("# Neutral costituents", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("L1PFJets neutral costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/neutral_costituents.png')
#
#
## distribuzione pt costituenti carichi
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[df_S['charge']!=0]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[df_S['charge']!=0]['pt']) / df_S[df_S['charge']!=0]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[df_B['charge']!=0]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[df_B['charge']!=0]['pt']) / df_B[df_B['charge']!=0]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ neutral costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_charged_costituents.png')
#
#
## distribuzione pt costituenti neutri
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[df_S['charge']==0]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[df_S['charge']==0]['pt']) / df_S[df_S['charge']==0]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[df_B['charge']==0]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[df_B['charge']==0]['pt']) / df_B[df_B['charge']==0]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ charged costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_neutral_costituents.png')
#
#
#
#
## distribuzione pt degli elettroni
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[(df_S['charge']!=0)&(df_S["particle_class_electron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[(df_S['charge']!=0)&(df_S["particle_class_electron"] == 1)]['pt']) / df_S[(df_S['charge']!=0)&(df_S["particle_class_electron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[(df_B['charge']!=0)&(df_B["particle_class_electron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[(df_B['charge']!=0)&(df_B["particle_class_electron"] == 1)]['pt']) / df_B[(df_B['charge']!=0)&(df_B["particle_class_electron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ charged costituents - electrons", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_charged_costituents_electrons.png')
#
#
## distribuzione pt dei muoni
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[(df_S['charge']!=0)&(df_S["particle_class_muon"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[(df_S['charge']!=0)&(df_S["particle_class_muon"] == 1)]['pt']) / df_S[(df_S['charge']!=0)&(df_S["particle_class_muon"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[(df_B['charge']!=0)&(df_B["particle_class_muon"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[(df_B['charge']!=0)&(df_B["particle_class_muon"] == 1)]['pt']) / df_B[(df_B['charge']!=0)&(df_B["particle_class_muon"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ charged costituents - muons", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_charged_costituents_muons.png')
#
#
## distribuzione pt degli adroni carichi
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[(df_S['charge']!=0)&(df_S["particle_class_charged_hadron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[(df_S['charge']!=0)&(df_S["particle_class_charged_hadron"] == 1)]['pt']) / df_S[(df_S['charge']!=0)&(df_S["particle_class_charged_hadron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[(df_B['charge']!=0)&(df_B["particle_class_charged_hadron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[(df_B['charge']!=0)&(df_B["particle_class_charged_hadron"] == 1)]['pt']) / df_B[(df_B['charge']!=0)&(df_B["particle_class_charged_hadron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ charged costituents - CH", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_charged_costituents_ch.png')
#
#
## distribuzione pt degli adroni neutroni
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[(df_S['charge']==0)&(df_S["particle_class_neutral_hadron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[(df_S['charge']==0)&(df_S["particle_class_neutral_hadron"] == 1)]['pt']) / df_S[(df_S['charge']==0)&(df_S["particle_class_neutral_hadron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[(df_B['charge']==0)&(df_B["particle_class_neutral_hadron"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[(df_B['charge']==0)&(df_B["particle_class_neutral_hadron"] == 1)]['pt']) / df_B[(df_B['charge']==0)&(df_B["particle_class_neutral_hadron"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ neutral costituents - NH", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_neutral_costituents_nh.png')
#
#
## distribuzione pt dei fotoni
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S[(df_S['charge']==0)&(df_S["particle_class_photon"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Signal", weights = np.ones_like(df_S[(df_S['charge']==0)&(df_S["particle_class_photon"] == 1)]['pt']) / df_S[(df_S['charge']==0)&(df_S["particle_class_photon"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B[(df_B['charge']==0)&(df_B["particle_class_photon"] == 1)]['pt'], range = (0, 50), bins = 16, label = "Background", weights = np.ones_like(df_B[(df_B['charge']==0)&(df_B["particle_class_photon"] == 1)]['pt']) / df_B[(df_B['charge']==0)&(df_B["particle_class_photon"] == 1)]['pt'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$p_T$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$p_T$ neutral costituents - Photons", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/pt_neutral_costituents_ph.png')
#
#
#
## Filtra le particelle cariche
## SEGNALE
#charged_df = df_S[df_S['charge'] != 0].copy()
#
## Crea bin di pT
#charged_df['pt_bin'] = pd.cut(charged_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='rel_eta', y='pt_bin', data=charged_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$')
#plt.xlabel(fr'$\Delta \eta$')
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_releta_ptbin_S_charged.png')
#
## BACKGROUND
#charged_df = df_B[df_B['charge'] != 0].copy()
#
## Crea bin di pT
#charged_df['pt_bin'] = pd.cut(charged_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='rel_eta', y='pt_bin', data=charged_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$')
#plt.xlabel(fr'$\Delta \eta$')
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_releta_ptbin_B_charged.png')
#
#
#
## Filtra le particelle neutre
## SEGNALE
#neutral_df = df_S[df_S['charge'] == 0].copy()
#
## Crea bin di pT
#neutral_df['pt_bin'] = pd.cut(neutral_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='rel_eta', y='pt_bin', data=neutral_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$')
#plt.xlabel(fr'$\Delta \eta$')
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_releta_ptbin_S_neutral.png')
#
#
## BACKGROUND
#
#neutral_df = df_B[df_B['charge'] == 0].copy()
#
## Crea bin di pT
#neutral_df['pt_bin'] = pd.cut(neutral_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='rel_eta', y='pt_bin', data=neutral_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$')
#plt.xlabel(fr'$\Delta \eta$')
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_releta_ptbin_B_neutral.png')
#
#
#
#
#df_S["jet_eta"] = df_S["eta"] - df_S["rel_eta"]
#df_B["jet_eta"] = df_B["eta"] - df_B["rel_eta"]
#
## Filtra le particelle neutre
#neutral_df = df_B[df_B['charge'] == 0].copy()
#
## Crea bin di pT
#neutral_df['pt_bin'] = pd.cut(neutral_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='jet_eta', y='pt_bin', data=neutral_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$', fontsize = 14)
#plt.xlabel(fr'$\Delta \eta$', fontsize = 14)
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.text(0.22, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.xticks(fontsize=14)
#plt.title("$p_T$ neutral costituents vs $\eta_{jet}$", loc = 'right', fontsize = 16)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_etajet_ptbin_B_neutral.png')
#
## Filtra le particelle neutre
#neutral_df = df_S[df_S['charge'] == 0].copy()
#
## Crea bin di pT
#neutral_df['pt_bin'] = pd.cut(neutral_df['pt'], bins=np.linspace(0, 30, 7), right = False)  # 10 bin
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='jet_eta', y='pt_bin', data=neutral_df, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$', fontsize = 14)
#plt.xlabel(r'$\eta_{jet}$', fontsize = 14)
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.text(0.22, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.xticks(fontsize=14)
#plt.title("$p_T$ neutral costituents vs $\eta_{jet}$", loc = 'right', fontsize = 16)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_etajet_ptbin_S_neutral.png')
#
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='charge', y='pt', data=df_S, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$', fontsize = 14)
#plt.xlabel(r'$charge$', fontsize = 14)
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.text(0.22, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.xticks(fontsize=14)
#plt.ylim(0, 80)
#plt.title("$p_T$ costituents vs charge", loc = 'right', fontsize = 16)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_pt_charge_S.png')
#
#
## Violin plot: asse x = rel_eta, asse y = pt_bin
#plt.figure(figsize=(10, 6), dpi=200)
#sns.violinplot(x='charge', y='pt', data=df_B, scale='width', inner='quartile', palette='viridis', bw=0.2)
#plt.ylabel(r'$p_T$', fontsize = 14)
#plt.xlabel(r'$charge$', fontsize = 14)
#plt.ylim(0, 80)
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.text(0.22, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.xticks(fontsize=14)
#plt.title("$p_T$ costituents vs charge", loc = 'right', fontsize = 16)
#plt.tight_layout()
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/violin_pt_charge_B.png')
#
#
#
#
## distribuzione numero costituenti neutri
#
#plt.figure(figsize = (8, 8), dpi = 200)
#plt.hist(df_S['eta'], range = (-10, 10), bins = 16, label = "Signal", weights = np.ones_like(df_S['eta']) / df_S['eta'].shape[0], histtype='step', linewidth=2, color = "red")
#plt.hist(df_B['eta'], range = (-10, 10), bins = 16, label = "Background", weights = np.ones_like(df_B['eta']) / df_B['eta'].shape[0], histtype='step', linewidth=2, color = "black")
#plt.xlabel("$\eta$", fontsize = 14)
#plt.ylabel("Frequency", fontsize = 14)
#plt.title("$\eta$ costituents", loc = 'right', fontsize = 16)
#plt.text(0.3, 1.005, r'$\mathbf{CMS}$' + r' $\mathit{Simulation}$', 
#         transform=plt.gca().transAxes, fontsize=16, verticalalignment='bottom', 
#         horizontalalignment='right')
#plt.gca().set_facecolor('white')
#plt.grid(True)
#plt.legend(loc = 'upper right')
#plt.savefig('/eos/home-v/vcamagni/L1TauID/model1/DATA/plots/eta_costituents.png')
