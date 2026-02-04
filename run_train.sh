# instal 
pip uninstall -y gradio
pip install "gradio==5.30.0" nnAudio wandb



python trainer.py \
    --exp_name uyghur_pop_lora 


python trainer.py \
    --exp_name uyghur_pop_lora \
    --every_n_train_steps 10
