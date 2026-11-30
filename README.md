# voice_focus
| 번호 | 역할 | 이름 | 지점 |
| --- | --- | --- | :---: |
| 1 | Jetson | 임민호 |<https://github.com/lnh24390/voice_focus/tree/minho>
| 2 |	음성 | 이재용 |<https://github.com/lnh24390/voice_focus/tree/jeayong>
|3|	비전|	최모세 |<https://github.com/lnh24390/voice_focus/tree/mosae>
|4|	융합|	이남호 |<https://github.com/lnh24390/voice_focus/tree/namho>


# 설치 과정 (Jetson 라이브러리·컨테이너 설치 착수 (①와 짝))

## 컨테이너 생성 
```
sudo docker run -it \  
    --name [ name  ] \             
    --runtime=nvidia \  
    --network=host \  
    --ipc=host \  
    -v ~/jetson-project:/workspace \  
    -w /workspace \  
    --entrypoint /bin/bash \  
    jetson-av:stable
```
