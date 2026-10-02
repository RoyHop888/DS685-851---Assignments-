--
-- PostgreSQL database dump
--

-- Dumped from database version 15.4 (Debian 15.4-2.pgdg120+1)
-- Dumped by pg_dump version 15.4 (Debian 15.4-2.pgdg120+1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: vector; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;


--
-- Name: EXTENSION vector; Type: COMMENT; Schema: -; Owner: 
--

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: detection_embeddings; Type: TABLE; Schema: public; Owner: postgres
--

CREATE TABLE public.detection_embeddings (
    det_pk bigint NOT NULL,
    run_id text,
    det_id text,
    keyframe_id integer,
    class_name text NOT NULL,
    confidence real NOT NULL,
    bbox real[] NOT NULL,
    map_x real,
    map_y real,
    map_yaw real,
    embedding_model text,
    embedding public.vector(512),
    ingested_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.detection_embeddings OWNER TO postgres;

--
-- Name: detection_embeddings_det_pk_seq; Type: SEQUENCE; Schema: public; Owner: postgres
--

CREATE SEQUENCE public.detection_embeddings_det_pk_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER TABLE public.detection_embeddings_det_pk_seq OWNER TO postgres;

--
-- Name: detection_embeddings_det_pk_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: postgres
--

ALTER SEQUENCE public.detection_embeddings_det_pk_seq OWNED BY public.detection_embeddings.det_pk;


--
-- Name: keyframes; Type: TABLE; Schema: public; Owner: postgres
--

CREATE TABLE public.keyframes (
    keyframe_db_id bigint NOT NULL,
    run_id text NOT NULL,
    keyframe_id bigint NOT NULL,
    seen_at_ns bigint NOT NULL,
    robot_map_x double precision NOT NULL,
    robot_map_y double precision NOT NULL,
    robot_map_yaw double precision NOT NULL,
    detection_count integer NOT NULL
);


ALTER TABLE public.keyframes OWNER TO postgres;

--
-- Name: keyframes_keyframe_db_id_seq; Type: SEQUENCE; Schema: public; Owner: postgres
--

CREATE SEQUENCE public.keyframes_keyframe_db_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER TABLE public.keyframes_keyframe_db_id_seq OWNER TO postgres;

--
-- Name: keyframes_keyframe_db_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: postgres
--

ALTER SEQUENCE public.keyframes_keyframe_db_id_seq OWNED BY public.keyframes.keyframe_db_id;


--
-- Name: object_observations; Type: TABLE; Schema: public; Owner: postgres
--

CREATE TABLE public.object_observations (
    observation_id bigint NOT NULL,
    object_id bigint NOT NULL,
    seen_at_ns bigint NOT NULL,
    map_x double precision NOT NULL,
    map_y double precision NOT NULL,
    map_yaw double precision NOT NULL,
    camera_x double precision NOT NULL,
    camera_y double precision NOT NULL,
    camera_z double precision NOT NULL,
    camera_qx double precision NOT NULL,
    camera_qy double precision NOT NULL,
    camera_qz double precision NOT NULL,
    camera_qw double precision NOT NULL,
    bearing_rad double precision NOT NULL,
    range_m double precision NOT NULL,
    bbox_xmin integer NOT NULL,
    bbox_ymin integer NOT NULL,
    bbox_xmax integer NOT NULL,
    bbox_ymax integer NOT NULL,
    confidence real NOT NULL,
    embedding public.vector(512) NOT NULL
);


ALTER TABLE public.object_observations OWNER TO postgres;

--
-- Name: object_observations_observation_id_seq; Type: SEQUENCE; Schema: public; Owner: postgres
--

CREATE SEQUENCE public.object_observations_observation_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER TABLE public.object_observations_observation_id_seq OWNER TO postgres;

--
-- Name: object_observations_observation_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: postgres
--

ALTER SEQUENCE public.object_observations_observation_id_seq OWNED BY public.object_observations.observation_id;


--
-- Name: semantic_objects; Type: TABLE; Schema: public; Owner: postgres
--

CREATE TABLE public.semantic_objects (
    object_id bigint NOT NULL,
    class_name text NOT NULL,
    map_x double precision NOT NULL,
    map_y double precision NOT NULL,
    map_z double precision NOT NULL,
    observation_count integer NOT NULL,
    mean_embedding public.vector(512) NOT NULL,
    first_seen_ns bigint NOT NULL,
    last_seen_ns bigint NOT NULL,
    CONSTRAINT semantic_objects_observation_count_check CHECK ((observation_count > 0))
);


ALTER TABLE public.semantic_objects OWNER TO postgres;

--
-- Name: semantic_objects_object_id_seq; Type: SEQUENCE; Schema: public; Owner: postgres
--

CREATE SEQUENCE public.semantic_objects_object_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER TABLE public.semantic_objects_object_id_seq OWNER TO postgres;

--
-- Name: semantic_objects_object_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: postgres
--

ALTER SEQUENCE public.semantic_objects_object_id_seq OWNED BY public.semantic_objects.object_id;


--
-- Name: detection_embeddings det_pk; Type: DEFAULT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.detection_embeddings ALTER COLUMN det_pk SET DEFAULT nextval('public.detection_embeddings_det_pk_seq'::regclass);


--
-- Name: keyframes keyframe_db_id; Type: DEFAULT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.keyframes ALTER COLUMN keyframe_db_id SET DEFAULT nextval('public.keyframes_keyframe_db_id_seq'::regclass);


--
-- Name: object_observations observation_id; Type: DEFAULT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.object_observations ALTER COLUMN observation_id SET DEFAULT nextval('public.object_observations_observation_id_seq'::regclass);


--
-- Name: semantic_objects object_id; Type: DEFAULT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.semantic_objects ALTER COLUMN object_id SET DEFAULT nextval('public.semantic_objects_object_id_seq'::regclass);


--
-- Name: detection_embeddings detection_embeddings_det_id_key; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.detection_embeddings
    ADD CONSTRAINT detection_embeddings_det_id_key UNIQUE (det_id);


--
-- Name: detection_embeddings detection_embeddings_pkey; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.detection_embeddings
    ADD CONSTRAINT detection_embeddings_pkey PRIMARY KEY (det_pk);


--
-- Name: keyframes keyframes_pkey; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.keyframes
    ADD CONSTRAINT keyframes_pkey PRIMARY KEY (keyframe_db_id);


--
-- Name: keyframes keyframes_run_id_keyframe_id_key; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.keyframes
    ADD CONSTRAINT keyframes_run_id_keyframe_id_key UNIQUE (run_id, keyframe_id);


--
-- Name: object_observations object_observations_pkey; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.object_observations
    ADD CONSTRAINT object_observations_pkey PRIMARY KEY (observation_id);


--
-- Name: semantic_objects semantic_objects_pkey; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.semantic_objects
    ADD CONSTRAINT semantic_objects_pkey PRIMARY KEY (object_id);


--
-- Name: object_observations_object_id_idx; Type: INDEX; Schema: public; Owner: postgres
--

CREATE INDEX object_observations_object_id_idx ON public.object_observations USING btree (object_id);


--
-- Name: semantic_objects_class_name_idx; Type: INDEX; Schema: public; Owner: postgres
--

CREATE INDEX semantic_objects_class_name_idx ON public.semantic_objects USING btree (class_name);


--
-- Name: object_observations object_observations_object_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.object_observations
    ADD CONSTRAINT object_observations_object_id_fkey FOREIGN KEY (object_id) REFERENCES public.semantic_objects(object_id) ON DELETE CASCADE;


--
-- PostgreSQL database dump complete
--

