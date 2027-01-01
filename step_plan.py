"""Eight looks at the film instead of ten.

A film walks a fixed grid of 16 times. The model is asked at eight of them, and each jump to the next one leans on the
answers before it. Where to look and how to mix are fixed numbers, found once on seven very different films and checked on
four others: two sizes, 12.5 and 25 fps, 5 and 10 seconds, with and without a reference. Nothing is tuned while you work.
"""
DEPTH = 3  # answers mixed in one jump
EIGHT = {
    "steps": 16,
    "stops": (0, 1, 2, 5, 8, 11, 13, 15),
    "mix": (((0.009433984756469727,),
              (0.010565996170043945, 0.0),
              (0.043263076337313675, -0.0037452417164833764, 0.0014577956625254182),
              (0.0643539572760799, -0.0017333743625261282, 0.0014038058765768384),
              (0.11825794192885691, -0.0053361601998191495, 0.0012086556450772235),
              (0.14890793952881753, -0.0054625819235509555, -0.00022284679059981672),
              (0.3394496098116676, -0.032096323860051054, -0.007888046903612398),
              (0.3181818127632141, 0.0, -0.0)),
             ((0.02173912525177002,),
              (0.023715436458587646, 0.0),
              (0.11162735674107607, -0.0284820053700255, 0.002979009190320271),
              (0.11785593829783468, -0.0013606414729083502, 0.0019257809033451537),
              (0.18128735926998088, -0.00922260788364828, 0.0010121762755631396),
              (0.19075460598569988, -0.02421774998837602, 0.0012953099591733253),
              (0.3079442562108373, -0.06257563326286798, -0.002944388200082694),
              (0.1666666716337204, 0.0, -0.0))),  # picture, sound: for each jump the newest answer first
}


def run(forward, video, audio, v_ts, a_ts, plan: dict = EIGHT):
    """A whole film. forward(video, t_video, audio, t_audio) -> (v_video, v_audio)."""
    if len(v_ts) - 1 != plan["steps"]:
        raise ValueError(f"this plan is for {plan['steps']} steps")
    past = []
    for k, i in enumerate(plan["stops"]):
        past = [forward(video, float(v_ts[i]), audio, float(a_ts[i])), *past][:DEPTH]
        for c, (vv, va) in zip(zip(plan["mix"][0][k], plan["mix"][1][k]), past):
            video, audio = video - c[0] * vv, audio - c[1] * va
    return video, audio
