docker run --runtime=nvidia -it --rm --shm-size="10g" --cap-add=SYS_ADMIN -v $PWD:/ssd/liubiao/openrlhf nvcr.io/nvidia/pytorch:25.02-py3 bash

docker run --runtime=nvidia -it --rm --shm-size="10g" \
    --cap-add=SYS_ADMIN \
    -v /ssd/liubiao/OpenRLHF:/ssd/liubiao/openrlhf \
    -v /ssd/liubiao/huggingface:/ssd/liubiao/huggingface \
    -v /ssd/liubiao/ric:/ssd/liubiao/ric \
    nvcr.io/nvidia/pytorch:25.04-py3 bash
