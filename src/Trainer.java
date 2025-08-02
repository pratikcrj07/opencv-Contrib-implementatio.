import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_face.LBPHFaceRecognizer;
import org.bytedeco.opencv.global.opencv_imgcodecs;

import java.io.File;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.List;

public class Trainer {
    public static void trainRecognizer() {
        String baseDir = "training_img";
        File baseFolder = new File(baseDir);
        File[] userDirs = baseFolder.listFiles(File::isDirectory);
        if (userDirs == null || userDirs.length == 0) {
            System.out.println("No user training folders found");
            return;
        }

        List<Mat> images = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        int label = 0;

        for (File userDir : userDirs) {
            label++;
            File[] imageFiles = userDir.listFiles((dir, name) -> name.endsWith(".png"));
            if (imageFiles == null) continue;

            for (File imgFile : imageFiles) {
                Mat img = opencv_imgcodecs.imread(imgFile.getAbsolutePath(), opencv_imgcodecs.IMREAD_GRAYSCALE);
                if (img.empty()) continue;
                images.add(img);
                labels.add(label);
            }
        }

        if (images.isEmpty()) {
            System.out.println("No images found for training");
            return;
        }

        MatVector imagesMat = new MatVector(images.size());
        Mat labelsMat = new Mat(images.size(), 1, org.bytedeco.opencv.global.opencv_core.CV_32SC1);
        IntBuffer labelsBuf = labelsMat.createBuffer();

        for (int i = 0; i < images.size(); i++) {
            imagesMat.put(i, images.get(i));
            labelsBuf.put(i, labels.get(i));
        }

        LBPHFaceRecognizer recognizer = LBPHFaceRecognizer.create();
        recognizer.train(imagesMat, labelsMat);
        recognizer.save("trained_model.yml");
        System.out.println("Training completed and model saved to trained_model.yml");
    }

    public static void main(String[] args) {
        trainRecognizer();
    }
}
