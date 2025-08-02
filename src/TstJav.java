import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_face.LBPHFaceRecognizer;
import org.bytedeco.opencv.global.opencv_core;

public class TstJav {
    public static void main(String[] args) {
        // Test OpenCV is working by creating a Mat
        Mat mat = new Mat();
        System.out.println("OpenCV Mat created: " + mat);

        // Test LBPH Face Recognizer
        LBPHFaceRecognizer recognizer = LBPHFaceRecognizer.create();
        System.out.println("LBPH Recognizer created: " + recognizer);

        // Show from where OpenCV native libs are loaded
        System.out.println("OpenCV loaded from: " +
                opencv_core.class.getProtectionDomain().getCodeSource().getLocation());
    }
}
