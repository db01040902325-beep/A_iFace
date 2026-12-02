"""Optional Raspberry Pi CSI capture using the system libcamera GStreamer plugin."""
class CsiCapture:
    def __init__(self):
        try:
            import gi
            gi.require_version('Gst', '1.0')
            gi.require_version('GstVideo', '1.0')
            from gi.repository import Gst, GstVideo
        except (ImportError, ValueError) as exc:
            raise RuntimeError('Install python3-gi, gir1.2-gstreamer-1.0, gir1.2-gst-plugins-base-1.0 and use system-site-packages') from exc
        import numpy as np
        self.Gst, self.GstVideo, self.np = Gst, GstVideo, np
        Gst.init(None)
        self.pipeline = Gst.parse_launch(
            'libcamerasrc ! video/x-raw,format=NV12,width=640,height=480,'
            'framerate=30/1,colorimetry=bt709 ! videoconvert ! '
            'video/x-raw,format=BGR ! appsink name=frames max-buffers=1 drop=true sync=false'
        )
        self.sink = self.pipeline.get_by_name('frames')
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.release()
            raise RuntimeError('CSI pipeline failed to start')

    def isOpened(self):
        return self.pipeline is not None

    def read(self):
        Gst = self.Gst
        sample = self.sink.emit('try-pull-sample', 10 * Gst.SECOND)
        if sample is None:
            msg = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if msg is not None and msg.type == Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                raise RuntimeError(f'CSI camera: {err.message}; {debug}')
            raise RuntimeError('CSI camera frame timeout or end of stream')
        info = self.GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buf = sample.get_buffer()
        meta = self.GstVideo.buffer_get_video_meta(buf)
        stride = int(meta.stride[0] if meta else info.stride[0])
        offset = int(meta.offset[0] if meta else info.offset[0])
        data = buf.extract_dup(0, buf.get_size())
        frame = self.np.ndarray((info.height, info.width, 3), dtype=self.np.uint8,
                                buffer=data, offset=offset, strides=(stride, 3, 1)).copy()
        return True, frame

    def release(self):
        if self.pipeline is not None:
            self.pipeline.set_state(self.Gst.State.NULL)
            self.pipeline = None
