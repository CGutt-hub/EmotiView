nextflow.enable.dsl=2

// =========================================================================
// 1. WORKFLOW INFRASTRUCTURE INCLUDES
// =========================================================================
include { data_discovery } from '../../../AnalysisToolbox/gitatbx/.bin/workflows/data_discovery.nf'

// =========================================================================
// 2. JOIN WORKFLOW INCLUDES
// =========================================================================
include {
    join as faiamplitudermssd_join; 
    join as spectrumrmssd_join; 
    join as faisam_join; 
    join as edasam_join; 
    join as hrvsam_join; 
    join as faieda_join; 
    join as faihrv_join;
    join as faiedarmssdsam_join
} from '../../../AnalysisToolbox/gitatbx/.bin/workflows/join.nf'

// =========================================================================
// 3. PROCESS INCLUDES
// =========================================================================

include {
    NATIVE_CHANNEL_L1 as eeg_channel;
    NATIVE_CHANNEL_L1 as eda_channel;
    NATIVE_CHANNEL_L1 as hrv_channel;
    NATIVE_CHANNEL_L1 as sam_channel
} from '../../../AnalysisToolbox/gitatbx/.bin/processes/NATIVE_CHANNEL_L1.nf'

include {
    NATIVE_CHANNEL_L2 as l1_wp1_channel;
    NATIVE_CHANNEL_L2 as l1_wp2_channel;
    NATIVE_CHANNEL_L2 as l1_wp3_s_f_channel;
    NATIVE_CHANNEL_L2 as l1_wp3_s_e_channel;
    NATIVE_CHANNEL_L2 as l1_wp3_s_h_channel;
    NATIVE_CHANNEL_L2 as l1_wp4_f_e_channel;
    NATIVE_CHANNEL_L2 as l1_wp4_f_h_channel;
    NATIVE_CHANNEL_L2 as l1_wp5_ml_channel
} from '../../../AnalysisToolbox/gitatbx/.bin/processes/NATIVE_CHANNEL_L2.nf'

include {
    NATIVE_MODULE as eeg_spectrum_analyzer;
    NATIVE_MODULE as eeg_fai_analyzer; 
    NATIVE_MODULE as eda_amplitude_analyzer;
    NATIVE_MODULE as ecg_peak_detector;
    NATIVE_MODULE as hrv_interval_analyzer;
    
    NATIVE_MODULE as l2_wp1_anova_analyzer;
    NATIVE_MODULE as l2_wp2_correl_analyzer;
    NATIVE_MODULE as l2_wp3_lmm_analyzer_val_fai; 
    NATIVE_MODULE as l2_wp3_lmm_analyzer_val_eda; 
    NATIVE_MODULE as l2_wp3_lmm_analyzer_val_hrv; 
    NATIVE_MODULE as l2_wp3_lmm_analyzer_arousal_fai; 
    NATIVE_MODULE as l2_wp3_lmm_analyzer_arousal_eda; 
    NATIVE_MODULE as l2_wp3_lmm_analyzer_arousal_hrv; 
    NATIVE_MODULE as l2_wp4_lmm_analyzer_fai_eda;
    NATIVE_MODULE as l2_wp4_lmm_analyzer_fai_hrv;
    NATIVE_MODULE as l2_wp5_ml_analyzer_val;
    NATIVE_MODULE as l2_wp5_ml_analyzer_arou
} from '../../../AnalysisToolbox/gitatbx/.bin/processes/NATIVE_MODULE.nf'

// =========================================================================
// 4. FINALIZE WORKFLOW INCLUDES
// =========================================================================
include {
    finalize as finalize_l1;
    finalize as finalize_l2
} from '../../../AnalysisToolbox/gitatbx/.bin/workflows/finalize.nf'

// =========================================================================
// UNIFIED PIPELINE ORCHESTRATOR
// =========================================================================
workflow {

    // STEP 1: Discovery & Staging (Level 1)
    data_discovery( params.input_dir, params.output_dir, params.participant_pattern )
    participant_context = data_discovery.out

    eeg_epochs_ch = eeg_channel( participant_context, "_eeg", "line" ).staged_channel
    eda_epochs_ch = eda_channel( participant_context, "_eda", "bar" ).staged_channel
    ecg_epochs_ch = hrv_channel( participant_context, "_ecg", "line" ).staged_channel
    sam_ch        = sam_channel( participant_context, "_sam", "bar" ).staged_channel

    // STEP 2: Feature Extraction (Level 1)
    eeg_spectrum_out  = eeg_spectrum_analyzer( params.python_exe, params.spectrum_analyzer_script, eeg_epochs_ch, "line", "l1", params.l1_spectrum_args ).signal
    eeg_fai_out       = eeg_fai_analyzer( params.python_exe, params.asymmetry_analyzer_script, eeg_spectrum_out, "bar", "l1", params.l1_asymmetry_args ).signal
    eda_amplitude_out = eda_amplitude_analyzer( params.python_exe, params.amplitude_analyzer_script, eda_epochs_ch, "bar", "l1", params.l1_amplitude_args ).signal
    ecg_peaks_out     = ecg_peak_detector( params.python_exe, params.peak_detection_script, ecg_epochs_ch, "line", "l1", params.l1_peak_detection_args ).signal
    hrv_rmssd_out     = hrv_interval_analyzer( params.python_exe, params.interval_analyzer_script, ecg_peaks_out, "bar", "l1", params.l1_interval_args ).signal

    // STEP 3: Feature Matrix Merging (Level 1 Joins)
    faiamplitudermssd_joined = faiamplitudermssd_join( [eeg_fai_out, eda_amplitude_out, hrv_rmssd_out], "l1", "fai-amplitude-rmssd", "epoch_id", "discrete" ).mixed_matrix
    spectrumrmssd_joined     = spectrumrmssd_join( [eeg_spectrum_out, hrv_rmssd_out], "l1", "spectrum-rmssd", "epoch_id", "discrete" ).mixed_matrix
    faisam_joined            = faisam_join( [eeg_fai_out, sam_ch], "l1", "fai-sam", "condition", "discrete" ).mixed_matrix
    edasam_joined            = edasam_join( [eda_amplitude_out, sam_ch], "l1", "eda-sam", "condition", "discrete" ).mixed_matrix
    hrvsam_joined            = hrvsam_join( [hrv_rmssd_out, sam_ch], "l1", "hrv-sam", "condition", "discrete" ).mixed_matrix
    faieda_joined            = faieda_join( [eeg_fai_out, eda_amplitude_out], "l1", "fai-eda", "epoch_id", "discrete" ).mixed_matrix
    faihrv_joined            = faihrv_join( [eeg_fai_out, hrv_rmssd_out], "l1", "fai-hrv", "epoch_id", "discrete" ).mixed_matrix
    faiedarmssdsam_joined    = faiedarmssdsam_join( [eeg_fai_out, eda_amplitude_out, hrv_rmssd_out, sam_ch], "l1", "fai-eda-rmssd-sam", "condition", "discrete" ).mixed_matrix

    root_l1_signals      = [ eeg_fai_out, eda_amplitude_out, hrv_rmssd_out ]
    sync_trigger_signals = [ faiamplitudermssd_joined, spectrumrmssd_joined, faisam_joined, edasam_joined, hrvsam_joined, faieda_joined, faihrv_joined, faiedarmssdsam_joined ]

    // STEP 4: Level 1 Finalization
    finalized_l1_ch = finalize_l1( root_l1_signals, sync_trigger_signals, "l1" ).finalized_path

    // STEP 5: Cohort Matrix Generation (Level 2 Channels)
    l1_wp1_binned     = l1_wp1_channel( finalized_l1_ch, "fai-amplitude-rmssd" ).cohort_file
    l1_wp2_binned     = l1_wp2_channel( finalized_l1_ch, "spectrum-rmssd" ).cohort_file
    l1_wp3_s_f_binned = l1_wp3_s_f_channel( finalized_l1_ch, "fai-sam" ).cohort_file
    l1_wp3_s_e_binned = l1_wp3_s_e_channel( finalized_l1_ch, "eda-sam" ).cohort_file
    l1_wp3_s_h_binned = l1_wp3_s_h_channel( finalized_l1_ch, "hrv-sam" ).cohort_file
    l1_wp4_f_e_binned = l1_wp4_f_e_channel( finalized_l1_ch, "fai-eda" ).cohort_file
    l1_wp4_f_h_binned = l1_wp4_f_h_channel( finalized_l1_ch, "fai-hrv" ).cohort_file
    l1_wp5_ml_binned  = l1_wp5_ml_channel( finalized_l1_ch, "fai-eda-rmssd-sam" ).cohort_file

    // STEP 6: Level 2 Workpackages & Finalization
    l2_wp1     = l2_wp1_anova_analyzer( params.python_exe, params.anova_analyzer_script, l1_wp1_binned, "none", "l2", params.l2_wp1_anova_args ).signal
    l2_wp2     = l2_wp2_correl_analyzer( params.python_exe, params.correl_analyzer_script, l1_wp2_binned, "heat", "l2", params.l2_wp2_correl_args ).signal
    l2_wp3_v_f = l2_wp3_lmm_analyzer_val_fai( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_f_binned, "bar", "l2", params.l2_wp3_val_fai_args ).signal
    l2_wp3_v_e = l2_wp3_lmm_analyzer_val_eda( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_e_binned, "bar", "l2", params.l2_wp3_val_eda_args ).signal
    l2_wp3_v_h = l2_wp3_lmm_analyzer_val_hrv( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_h_binned, "bar", "l2", params.l2_wp3_val_hrv_args ).signal
    l2_wp3_a_f = l2_wp3_lmm_analyzer_arousal_fai( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_f_binned, "bar", "l2", params.l2_wp3_arousal_fai_args ).signal
    l2_wp3_a_e = l2_wp3_lmm_analyzer_arousal_eda( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_e_binned, "bar", "l2", params.l2_wp3_arousal_eda_args ).signal
    l2_wp3_a_h = l2_wp3_lmm_analyzer_arousal_hrv( params.python_exe, params.lmm_analyzer_script, l1_wp3_s_h_binned, "bar", "l2", params.l2_wp3_arousal_hrv_args ).signal
    l2_wp4_e   = l2_wp4_lmm_analyzer_fai_eda( params.python_exe, params.lmm_analyzer_script, l1_wp4_f_e_binned, "scatter", "l2", params.l2_wp4_fai_eda_args ).signal
    l2_wp4_h   = l2_wp4_lmm_analyzer_fai_hrv( params.python_exe, params.lmm_analyzer_script, l1_wp4_f_h_binned, "scatter", "l2", params.l2_wp4_fai_hrv_args ).signal
    l2_wp5_v   = l2_wp5_ml_analyzer_val( params.python_exe, params.multimodal_classifier_script, l1_wp5_ml_binned, "bar", "l2", params.l2_wp5_ml_val_target ).signal
    l2_wp5_a   = l2_wp5_ml_analyzer_arou( params.python_exe, params.multimodal_classifier_script, l1_wp5_ml_binned, "bar", "l2", params.l2_wp5_ml_arousal_target ).signal

    root_l2_signals      = [ l2_wp1, l2_wp2, l2_wp3_v_f, l2_wp3_v_e, l2_wp3_v_h, l2_wp3_a_f, l2_wp3_a_e, l2_wp3_a_h, l2_wp4_e, l2_wp4_h, l2_wp5_v, l2_wp5_a ]

    finalize_l2( root_l2_signals, root_l2_signals, "l2" )
}