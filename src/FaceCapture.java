import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;
import org.bytedeco.opencv.opencv_videoio.VideoCapture;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.global.opencv_imgcodecs;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.io.File;

public class FaceCapture extends JPanel implements Runnable {
    private VideoCapture camera;
    private Mat frame;
    private BufferedImage image;
    private boolean captureRequested = false;
    private int count = 0;
    private final String username = "user1"; // Make dynamic if needed
    private final CascadeClassifier faceDetector = new CascadeClassifier("C:\\Users\\pratik_icy\\IdeaProjects\\h\\src\\haarcascade_frontalface_default.xml");

    public FaceCapture() {
        frame = new Mat();
        camera = new VideoCapture(0);
        addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent e) {
                if (e.getKeyCode() == KeyEvent.VK_SPACE) {
                    captureRequested = true;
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

                if (captureRequested && faces.size() > 0 && count < 20) {
                    File userDir = new File("training_img", username);
                    if (!userDir.exists()) userDir.mkdirs();

                    Rect rect = faces.get(0);
                    Mat face = new Mat(frame, rect);
                    Mat gray = new Mat();
                    opencv_imgproc.cvtColor(face, gray, opencv_imgproc.COLOR_BGR2GRAY);
                    Mat resized = new Mat();
                    opencv_imgproc.resize(gray, resized, new Size(160, 160));

                    String filename = userDir.getAbsolutePath() + File.separator + username + "_" + count + ".png";
                    opencv_imgcodecs.imwrite(filename, resized);
                    System.out.println("Saved: " + filename);
                    count++;
                    captureRequested = false;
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
        JFrame frame = new JFrame("Face Capture");
        FaceCapture panel = new FaceCapture();
        frame.setSize(640, 480);
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.add(panel);
        frame.setVisible(true);
        new Thread(panel).start();
    }
}
