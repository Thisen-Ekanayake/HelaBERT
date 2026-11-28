import wandb
api = wandb.Api()
run = api.run("/thisen-ekanayake/bert-pretraining/runs/gbd871ap")

print(run.history())