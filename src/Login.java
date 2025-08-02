import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_face.LBPHFaceRecognizer;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;
import org.bytedeco.opencv.opencv_videoio.VideoCapture;
import org.bytedeco.opencv.global.opencv_imgproc;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.io.File;
import java.nio.IntBuffer;
import java.util.HashMap;
import java.util.Map;

public class Login extends JPanel implements Runnable {
    private final CascadeClassifier faceDetector = new CascadeClassifier("C:\\Users\\pratik_icy\\IdeaProjects\\h\\src\\haarcascade_frontalface_default.xml");
    private final LBPHFaceRecognizer recognizer = LBPHFaceRecognizer.create();
    private final Map<Integer, String> labelMap = new HashMap<>();
    private VideoCapture camera;
    private Mat frame;
    private BufferedImage image;
    private boolean checkRequested = false;

    public Login() {
        frame = new Mat();
        camera = new VideoCapture(0);
        recognizer.read("trained_model.yml");

        // Label map for showing usernames
        labelMap.put(1, "user1");
        labelMap.put(2, "user2");
        // Add more mappings as needed

        addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent e) {
                if (e.getKeyCode() == KeyEvent.VK_SPACE) {
                    checkRequested = true;
                }
            }
        });
        setFocusable(true);
    }

    @Override
    public void run() {
        while (camera.isOpened()) {
            if (camera.read(frame)) {
                RectVector faces = new RectVector();
                faceDetector.detectMultiScale(frame, faces);
                image = convertMatToImage(frame);

                if (checkRequested && faces.size() > 0) {
                    Rect rect = faces.get(0);
                    Mat face = new Mat(frame, rect);

                    Mat gray = new Mat();
                    opencv_imgproc.cvtColor(face, gray, opencv_imgproc.COLOR_BGR2GRAY);
                    opencv_imgproc.resize(gray, gray, new Size(160, 160));

                    int[] label = new int[1];
                    double[] confidence = new double[1];
                    recognizer.predict(gray, label, confidence);

                    System.out.println("🔍 Predicted label: " + label[0] + ", Confidence: " + confidence[0]);
                    if (confidence[0] < 50) {
                        String userName = labelMap.getOrDefault(label[0], "Unknown");
                        JOptionPane.showMessageDialog(this, "✅ Welcome, " + userName);
                    } else {
                        JOptionPane.showMessageDialog(this, "❌ Unknown user. Try again.");
                    }
                    checkRequested = false;
                }
                repaint();
            }
        }
    }

    private BufferedImage convertMatToImage(Mat mat) {
        int width = mat.cols();
        int height = mat.rows();
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_3BYTE_BGR);
        mat.data().get(((DataBufferByte) img.getRaster().getDataBuffer()).getData());
        return img;
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        if (image != null) g.drawImage(image, 0, 0, getWidth(), getHeight(), null);
    }

    public static void main(String[] args) {
        JFrame frame = new JFrame("Face Login");
        Login panel = new Login();
        frame.setSize(640, 480);
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.add(panel);
        frame.setVisible(true);
        new Thread(panel).start();
    }
}
