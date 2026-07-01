import numpy as np

video = np.load("video.npy")
camera = np.load("camera.npy")

print(video.shape)
print(camera.shape)

def percent_missing(data):
    missing = (data[:,:,0] == 0).sum()
    total = data.shape[0]*data.shape[1]
    return missing/total

print(percent_missing(video))
print(percent_missing(camera))

nose_video = video[:,0]
nose_camera = camera[:,0]

vel_video = np.linalg.norm(nose_video[1:] - nose_video[:-1], axis=1)
vel_camera = np.linalg.norm(nose_camera[1:] - nose_camera[:-1], axis=1)

print(np.mean(vel_video))
print(np.mean(vel_camera))