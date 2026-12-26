"""Explicit original loss-function availability and tank activation policy.
No replacement implementations. Original Metrics is always retained.
"""
from katatank.nn_model import verify

# Status is about the tank runtime, not existence of original Go code.
METHODS={
    "loss_policy_player_samplewise":"active",
    "loss_policy_opponent_samplewise":"conditional_active",
    "loss_qvalues_samplewise":"partial_q_winloss",
    "loss_value_samplewise":"active",
    "loss_td_value_samplewise":"active",
    "loss_td_score_samplewise":"disabled_go",
    "loss_ownership_samplewise":"disabled_go",
    "loss_scoring_samplewise":"disabled_go",
    "loss_futurepos_samplewise":"conditional_active",
    "loss_seki_samplewise":"disabled_go",
    "loss_scoremean_samplewise":"disabled_go",
    "loss_scorebelief_cdf_samplewise":"disabled_go",
    "loss_scorebelief_pdf_samplewise":"disabled_go",
    "loss_scorestdev_samplewise":"disabled_go",
    "loss_lead_samplewise":"disabled_go",
    "loss_variance_time_samplewise":"conditional_active",
    "loss_shortterm_value_error_samplewise":"conditional_active",
    "loss_shortterm_score_error_samplewise":"disabled_go",
}
def tank_loss(metrics,name,*args,auxiliary=False,trajectory_auxiliary=False,**kwargs):
    if METHODS.get(name)!="active" and not (auxiliary is True and name=="loss_shortterm_value_error_samplewise") and not (trajectory_auxiliary is True and name in ("loss_policy_opponent_samplewise","loss_futurepos_samplewise","loss_variance_time_samplewise")):raise ValueError("loss not enabled for tank: "+name)
    return getattr(metrics,name)(*args,**kwargs)

def original_q_winloss(metrics,*args):
    # Preserve both original loss outputs in source, only route W/L to training.
    return metrics.loss_qvalues_samplewise(*args)[0]

def original_go_reference(config_name="b2c16",pos_len=9):
    """Explicit separate reference route, never passed to the tank trainer.
    Original model and original Metrics, with no resized projections.
    """
    verify()
    from katago.train import modelconfigs,model_pytorch
    from katago.train.metrics_pytorch import Metrics
    model=model_pytorch.Model(modelconfigs.get_config(config_name),pos_len)
    model.initialize()
    return model,Metrics(1,model)

# Every term in the original metrics_dict_batchwise_single_heads_output loss_sum.
# Soft/optimistic branches share the player/opponent loss method but are
# separate objectives, so a method count alone cannot certify completeness.
TERMS={
    "loss_policy_player":"active",
    "loss_policy_opponent":"conditional_active",
    "loss_policy_player_soft":"conditional_active",
    "loss_policy_opponent_soft":"conditional_active",
    "loss_longoptimistic_policy":"conditional_active",
    "loss_shortoptimistic_policy":"conditional_active",
    "loss_value":"active",
    "loss_td_value1":"active",
    "loss_td_value2":"active",
    "loss_td_value3":"active",
    "loss_td_score":"disabled_go",
    "loss_ownership":"disabled_go",
    "loss_scoring":"disabled_go",
    "loss_futurepos":"conditional_active",
    "loss_seki":"disabled_go",
    "loss_scoremean":"disabled_go",
    "loss_scorebelief_cdf":"disabled_go",
    "loss_scorebelief_pdf":"disabled_go",
    "loss_scorestdev":"disabled_go",
    "loss_lead":"disabled_go",
    "loss_variance_time":"conditional_active",
    "loss_shortterm_value_error":"conditional_active",
    "loss_shortterm_score_error":"disabled_go",
    "loss_qvalues_winloss":"conditional_active",
    "loss_qvalues_score":"disabled_go",
}
