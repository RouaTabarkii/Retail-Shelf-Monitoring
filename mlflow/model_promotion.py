from mlflow import MlflowClient


def promote_if_better(name, candidate_version, metric="metrics/mAP50", min_gain=0.005):

    client = MlflowClient()
    cand = client.get_model_version(name, candidate_version)

    cand_score = client.get_run(cand.run_id).data.metrics[metric]
    aliases = client.get_registered_model(name).aliases
    prod_score = float("-inf")
    if "champion" in aliases:
        prod = client.get_model_version(name, aliases["champion"])
        prod_score = client.get_run(prod.run_id).data.metrics[metric]
    if cand_score >= prod_score + min_gain:
        client.set_registered_model_alias(name, "champion", candidate_version)
        client.set_model_version_tag(name, candidate_version, "promoted_by", "ci")

        return True

    return False
