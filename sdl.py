import ffmpeg

def image_to_video(image_path, video_path, duration=5):
    (
        ffmpeg
        .input(image_path, loop=1, t=duration)
        .output(video_path, vcodec='libx264', pix_fmt='yuv420p', r=1)
        .run()
    )

image_path = 'AI_Image.jpg'
video_path = 'AI_Image.mp4'
image_to_video(image_path, video_path)