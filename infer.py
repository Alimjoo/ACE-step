import click
import os

from acestep.pipeline_ace_step import ACEStepPipeline
from acestep.data_sampler import DataSampler


def sample_data(json_data):
    return (
        json_data["audio_duration"],
        json_data["prompt"],
        json_data["lyrics"],
        json_data["infer_step"],
        json_data["guidance_scale"],
        json_data["scheduler_type"],
        json_data["cfg_type"],
        json_data["omega_scale"],
        ", ".join(map(str, json_data["actual_seeds"])),
        json_data["guidance_interval"],
        json_data["guidance_interval_decay"],
        json_data["min_guidance_scale"],
        json_data["use_erg_tag"],
        json_data["use_erg_lyric"],
        json_data["use_erg_diffusion"],
        ", ".join(map(str, json_data["oss_steps"])),
        json_data["guidance_scale_text"] if "guidance_scale_text" in json_data else 0.0,
        (
            json_data["guidance_scale_lyric"]
            if "guidance_scale_lyric" in json_data
            else 0.0
        ),
    )


@click.command()
@click.option(
    "--checkpoint_path", type=str, default="", help="Path to the checkpoint directory"
)
@click.option("--bf16", type=bool, default=True, help="Whether to use bfloat16")
@click.option(
    "--torch_compile", type=bool, default=False, help="Whether to use torch compile"
)
@click.option(
    "--cpu_offload", type=bool, default=False, help="Whether to use CPU offloading (only load current stage's model to GPU)"
)
@click.option(
    "--overlapped_decode", type=bool, default=False, help="Whether to use overlapped decoding (run dcae and vocoder using sliding windows)"
)
@click.option("--device_id", type=int, default=0, help="Device ID to use")
@click.option("--output_path", type=str, default=None, help="Path to save the output")
@click.option("--lora_path", type=str, default="none", help="LoRA folder path or HF repo")
@click.option("--lora_weight", type=float, default=1.0, help="LoRA weight (e.g., 0.7~1.2)")

def main(checkpoint_path, bf16, torch_compile, cpu_offload, overlapped_decode, device_id, output_path, lora_path, lora_weight):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)

    model_demo = ACEStepPipeline(
        checkpoint_dir=checkpoint_path,
        dtype="bfloat16" if bf16 else "float32",
        torch_compile=torch_compile,
        cpu_offload=cpu_offload,
        overlapped_decode=overlapped_decode
    )
    print(model_demo)

    data_sampler = DataSampler()

    json_data = data_sampler.sample(lora_name_or_path = lora_path)
    json_data["prompt"] = "uyghur pop, male vocal, acoustic guitar, sentimental, ballad, emotional, slow tempo, unplugged, melancholic, love song, raw vocal"

    json_data["lyrics"] = """
    [Verse]
    گۈزەللىك بار يارنىڭ چىھرىدە
    تېخى قۇياش سۆيۈپ باقمىغان
    گۈزەللىك بار يارنىڭ چىھرىدە
    تېخى قۇياش سۆيۈپ باقمىغان
    
    [Chorus]
    بىر سېھىر بار شەھلا كۆزدە
    ھېچكىم ئۇنى كۆرۈپ باقمىغان
    بىر سېھىر بار شەھلا كۆزدە
    ھېچكىم ئۇنى كۆرۈپ باقمىغان
    
    [Verse]
    كۈيلەر خۇددى بۇلبۇل گويا دە
    ئىنساندا كۆرۈلۈپ باقمىغان
    كۈيلەر خۇددى بۇلبۇل گويا دە
    ئىنساندا كۆرۈلۈپ باقمىغان
    
    [Outro]
    چۈشەنمەيدۇ سۆيگۈ قەدرىنى
    يار ئىشقىدا كۈيۈپ باقمىغان
    چۈشەنمەيدۇ سۆيگۈ قەدرىنى
    يار ئىشقىدا كۈيۈپ باقمىغان
    يار ئىشقىدا كۈيۈپ باقمىغان
    """
    # # 2) override the preset params that affect output a lot
    # json_data["audio_duration"] = 60          # seconds
    # json_data["infer_step"] = 60             # quality vs speed
    # json_data["guidance_scale"] = 15         # prompt/lyrics strength
    # json_data["scheduler_type"] = "euler"
    # json_data["cfg_type"] = "apg"
    # json_data["omega_scale"] = 10

    # # seeds: fix for repeatability; remove to get random results each run
    # json_data["actual_seeds"] = [1234]

    # # guidance window
    # json_data["guidance_interval"] = 0.5
    # json_data["guidance_interval_decay"] = 0.0
    # json_data["min_guidance_scale"] = 3

    # # ERG options (leave as-is unless you know you want them off)
    # json_data["use_erg_tag"] = True
    # json_data["use_erg_lyric"] = True
    # json_data["use_erg_diffusion"] = True

    # # optional
    # json_data["oss_steps"] = []              # keep empty for normal sampling
    # json_data["guidance_scale_text"] = 0.0
    # json_data["guidance_scale_lyric"] = 0.0
    json_data = sample_data(json_data)
    print(json_data)

    (
        audio_duration,
        prompt,
        lyrics,
        infer_step,
        guidance_scale,
        scheduler_type,
        cfg_type,
        omega_scale,
        manual_seeds,
        guidance_interval,
        guidance_interval_decay,
        min_guidance_scale,
        use_erg_tag,
        use_erg_lyric,
        use_erg_diffusion,
        oss_steps,
        guidance_scale_text,
        guidance_scale_lyric,
    ) = json_data

    model_demo(
        audio_duration=audio_duration,
        prompt=prompt,
        lyrics=lyrics,
        infer_step=infer_step,
        guidance_scale=guidance_scale,
        scheduler_type=scheduler_type,
        cfg_type=cfg_type,
        omega_scale=omega_scale,
        manual_seeds=manual_seeds,
        guidance_interval=guidance_interval,
        guidance_interval_decay=guidance_interval_decay,
        min_guidance_scale=min_guidance_scale,
        use_erg_tag=use_erg_tag,
        use_erg_lyric=use_erg_lyric,
        use_erg_diffusion=use_erg_diffusion,
        oss_steps=oss_steps,
        guidance_scale_text=guidance_scale_text,
        guidance_scale_lyric=guidance_scale_lyric,
        save_path=output_path,
        lora_name_or_path=lora_path,
        lora_weight=lora_weight,
    )


if __name__ == "__main__":
    main()
