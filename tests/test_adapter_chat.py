import base64
import io
import unittest
from PIL import Image
from zhengdao.adapter_chat import conversation


class ChatTests(unittest.TestCase):
    def test_local_image_and_text(self):
        stream = io.BytesIO(); Image.new('RGB',(12,8)).save(stream,format='JPEG')
        url = 'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()
        result = conversation({'messages':[{'role':'system','content':'system'},
            {'role':'user','content':[{'type':'text','text':'instruction'},
            {'type':'image_url','image_url':{'url':url}}]}]})
        self.assertEqual(result[0]['content'],'system')
        self.assertEqual(result[1]['content'][0]['text'],'instruction')
        self.assertEqual(result[1]['content'][1]['image'].size,(12,8))

    def test_remote_image_rejected(self):
        with self.assertRaises(ValueError):
            conversation({'messages':[{'role':'user','content':[{'type':'image_url',
                'image_url':{'url':'https://example.com/image.jpg'}}]}]})
